"""Serve harness configurations from standalone agent config files."""

import datetime
import json
from typing import Any, List

from cryptography.fernet import Fernet, InvalidToken

from hyperforge.agent_configurations import HarnessAgentRecord
from hyperforge.db import exceptions
from hyperforge.db.servers import InMemoryServerStore
from hyperforge.harness.config import HarnessAgentConfig
from hyperforge.harness_sdk import (
    AgentSkill,
    InMemoryAuditStore,
    InMemoryHarnessMemory,
    InMemoryHarnessStorage,
    ToolkitConfig,
)
from hyperforge.models import MemoryConfig, Rules
from hyperforge.procedural import GuidanceRuntimeSettings, InMemoryProceduralGraphStore
from hyperforge.prompts import PromptConfig
from hyperforge.standalone.config import StandaloneAgentConfig
from hyperforge.standalone.const import STANDALONE_ACCOUNT

_EPOCH = datetime.datetime.now()


class StaticAgentManager:
    _config: dict[str, StandaloneAgentConfig]

    def __init__(self, config: dict[str, StandaloneAgentConfig]) -> None:
        self._config = config
        self._oauth_fernet = Fernet(Fernet.generate_key())
        self._oauth_credentials: dict[tuple[str, str, str, str, str], str] = {}
        self.procedural_store = InMemoryProceduralGraphStore()
        self.audit_store = InMemoryAuditStore()
        self.server_store = InMemoryServerStore(self.ensure_agent_exists)
        self._harness_storages: dict[tuple[str, str], InMemoryHarnessStorage] = {}
        self._harness_memories: dict[tuple[str, str], InMemoryHarnessMemory] = {}

    def get_harness_storage(
        self, account: str, agent_id: str
    ) -> InMemoryHarnessStorage:
        key = (account, agent_id)
        storage = self._harness_storages.get(key)
        if storage is None:
            storage = InMemoryHarnessStorage()
            self._harness_storages[key] = storage
        return storage

    def get_harness_memory(self, account: str, agent_id: str) -> InMemoryHarnessMemory:
        key = (account, agent_id)
        memory = self._harness_memories.get(key)
        if memory is None:
            memory = InMemoryHarnessMemory()
            self._harness_memories[key] = memory
        return memory

    async def initialize(self) -> None:
        await self.sync_procedural_from_config()

    async def sync_procedural_from_config(self) -> None:
        for agent_id, agent_cfg in self._config.items():
            guidance = agent_cfg.procedural_guidance
            if guidance is None:
                continue
            existing = await self.procedural_store.get_binding(
                STANDALONE_ACCOUNT, agent_id, "default"
            )
            if existing is None:
                await self.procedural_store.upsert_settings(
                    STANDALONE_ACCOUNT,
                    agent_id,
                    "default",
                    guidance_settings=GuidanceRuntimeSettings.from_guidance_config(
                        guidance
                    ),
                )
                await self.procedural_store.create_version(
                    STANDALONE_ACCOUNT,
                    agent_id,
                    "default",
                    guidance.graph,
                    status="active",
                    source="manual",
                    promote=True,
                )

    async def finalize(self) -> None:
        pass

    def _get_agent(self, agent_id: str) -> StandaloneAgentConfig:
        agent_config = self._config.get(agent_id)
        if not agent_config:
            raise exceptions.NotFoundError(f"Agent '{agent_id}' not found")
        return agent_config

    async def get_sync_oauth_credentials(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        provider: str,
        sync_config_id: str,
    ) -> dict[str, str] | None:
        key = (account, user_id, agent_id, provider, sync_config_id)
        encrypted_credentials = self._oauth_credentials.get(key)
        if encrypted_credentials is None:
            return None
        try:
            credentials = json.loads(
                self._oauth_fernet.decrypt(encrypted_credentials.encode()).decode()
            )
        except (InvalidToken, json.JSONDecodeError) as exc:
            raise ValueError("Invalid stored OAuth credentials") from exc
        if not isinstance(credentials, dict) or not all(
            isinstance(name, str) and isinstance(value, str)
            for name, value in credentials.items()
        ):
            raise ValueError("Invalid stored OAuth credentials")
        return credentials

    async def upsert_sync_oauth_credentials(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        provider: str,
        sync_config_id: str,
        credentials: dict[str, str],
    ) -> None:
        key = (account, user_id, agent_id, provider, sync_config_id)
        payload = json.dumps(credentials, sort_keys=True, separators=(",", ":"))
        self._oauth_credentials[key] = self._oauth_fernet.encrypt(
            payload.encode()
        ).decode()

    async def upsert_sync_oauth_credentials_batch(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        credentials_by_config: dict[str, tuple[str, dict[str, str]]],
    ) -> None:
        encrypted_credentials = {}
        for sync_config_id, (provider, credentials) in credentials_by_config.items():
            key = (account, user_id, agent_id, provider, sync_config_id)
            payload = json.dumps(credentials, sort_keys=True, separators=(",", ":"))
            encrypted_credentials[key] = self._oauth_fernet.encrypt(
                payload.encode()
            ).decode()
        self._oauth_credentials.update(encrypted_credentials)

    async def ensure_agent_exists(self, account: str, agent_id: str) -> None:
        self._get_agent(agent_id)

    async def get_mcp_export(self, account: str, agent_id: str):
        agent = self._get_agent(agent_id)
        if agent.mcp is not None and agent.mcp.description is None:
            return agent.mcp.model_copy(update={"description": agent.description})
        return agent.mcp

    async def get_driver(self, account: str, agent_id: str, driver: str) -> Any:
        agent_config = self._get_agent(agent_id)
        for drv in agent_config.drivers:
            if drv.identifier == driver:
                return drv
        raise exceptions.NotFoundError(
            f"Source '{driver}' not found in agent '{agent_id}'"
        )

    async def get_drivers(self, account: str, agent_id: str) -> List[Any]:
        agent_config = self._get_agent(agent_id)
        return list(agent_config.drivers)

    async def get_toolkits(self, account: str, agent_id: str) -> List[ToolkitConfig]:
        return list(self._get_agent(agent_id).toolkits)

    async def get_skills(self, account: str, agent_id: str) -> List[AgentSkill]:
        return list(self._get_agent(agent_id).skills)

    async def get_agent_config_basic(
        self, account: str, agent_id: str
    ) -> HarnessAgentRecord:
        agent_config = self._get_agent(agent_id)
        return HarnessAgentRecord(
            account=account,
            agent_id=agent_id,
            memory=agent_config.memory.model_dump(),
            description=agent_config.description,
            title=agent_config.title or agent_id,
            instructions=agent_config.system_prompt,
            created=_EPOCH,
            modified=_EPOCH,
        )

    async def get_agent_config(
        self,
        account: str,
        agent_id: str,
        internal_nucliadb_url: str | None = None,
        default_memory: bool = False,
    ) -> HarnessAgentConfig:
        built = self._get_agent(agent_id).to_harness_config()
        active = await self.procedural_store.get_active_guidance_config(
            account, agent_id, "default"
        ) or await self.procedural_store.get_active_guidance_config(
            "standalone", agent_id, "default"
        )
        if active is not None:
            pg_ver, pg_cfg = active
            built = built.model_copy(
                update={
                    "procedural_guidance": pg_cfg,
                    "procedural_graph_version_id": pg_ver.id,
                }
            )
        return built

    async def get_prompt(
        self, agent_id: str, account: str, prompt_id: str
    ) -> PromptConfig:
        agent_config = self._get_agent(agent_id)
        for prompt in agent_config.prompts:
            if prompt.prompt_id == prompt_id:
                return prompt
        raise exceptions.NotFoundError(
            f"Prompt '{prompt_id}' not found in agent '{agent_id}'"
        )

    async def get_prompts(self, agent_id: str, account: str) -> List[PromptConfig]:
        agent_config = self._get_agent(agent_id)
        return list(agent_config.prompts)

    async def get_rules(self, account: str, agent_id: str) -> Rules:
        agent_config = self._get_agent(agent_id)
        return agent_config.rules

    async def get_memory(
        self,
        account: str,
        agent_id: str,
        internal_nucliadb_url: str | None = None,
    ) -> MemoryConfig:
        del account, internal_nucliadb_url
        return self._get_agent(agent_id).memory

    async def set_memory(
        self, agent_id: str, account: str, memory: MemoryConfig
    ) -> None:
        del account
        agent_config = self._get_agent(agent_id)
        agent_config.memory = memory
