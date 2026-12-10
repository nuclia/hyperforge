"""
StaticAgentManager — serves unified `HarnessAgentConfig` workflows from an
in-memory `StandaloneConfig` rather than PostgreSQL.
"""

import datetime
import json
from typing import Any, List

from cryptography.fernet import Fernet, InvalidToken

from hyperforge.db import exceptions
from hyperforge.harness.config import HarnessAgentConfig
from hyperforge.harness_sdk import (
    SYSTEM_PROMPT,
    AgentSkill,
    InMemoryAuditStore,
    InMemoryHarnessMemory,
    InMemoryHarnessStorage,
    ToolkitConfig,
)
from hyperforge.llm_config import llm_defaults
from hyperforge.models import MemoryConfig, Rules
from hyperforge.procedural import GuidanceRuntimeSettings, InMemoryProceduralGraphStore
from hyperforge.prompts import PromptConfig
from hyperforge.standalone.config import FlatAgentConfig, StandaloneAgentConfig
from hyperforge.standalone.const import STANDALONE_ACCOUNT
from hyperforge.workflows import HarnessAgentRecord, WorkflowData

_EPOCH = datetime.datetime.now()


class StaticAgentManager:
    _config: dict[str, StandaloneAgentConfig]

    def __init__(self, config: dict[str, StandaloneAgentConfig]) -> None:
        self._config = config
        self._oauth_fernet = Fernet(Fernet.generate_key())
        self._oauth_credentials: dict[tuple[str, str, str, str, str], str] = {}
        self.procedural_store = InMemoryProceduralGraphStore()
        self.audit_store = InMemoryAuditStore()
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
            runs = (
                [("default", agent_cfg)]
                if isinstance(agent_cfg, FlatAgentConfig)
                else agent_cfg.workflows.items()
            )
            for wf_id, wf_cfg in runs:
                if wf_cfg.procedural_guidance is not None:
                    existing = await self.procedural_store.get_binding(
                        STANDALONE_ACCOUNT, agent_id, wf_id
                    )
                    if existing is None:
                        await self.procedural_store.upsert_settings(
                            STANDALONE_ACCOUNT,
                            agent_id,
                            wf_id,
                            guidance_settings=GuidanceRuntimeSettings.from_guidance_config(
                                wf_cfg.procedural_guidance
                            ),
                        )
                        await self.procedural_store.create_version(
                            STANDALONE_ACCOUNT,
                            agent_id,
                            wf_id,
                            wf_cfg.procedural_guidance.graph,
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

    async def ensure_workflow_active(
        self, account: str, agent_id: str, workflow_id: str
    ) -> None:
        agent_config = self._get_agent(agent_id)
        workflow_ids = (
            ("default",)
            if isinstance(agent_config, FlatAgentConfig)
            else agent_config.workflows
        )
        if workflow_id not in workflow_ids:
            raise exceptions.NotFoundError("Workflow not found")

    def _build_harness_config(
        self, agent_config: StandaloneAgentConfig, workflow_id: str = "default"
    ) -> HarnessAgentConfig:
        if isinstance(agent_config, FlatAgentConfig):
            if workflow_id != "default":
                raise exceptions.NotFoundError(
                    f"Workflow '{workflow_id}' not found in agent"
                )
            return agent_config.to_harness_config()
        workflow = agent_config.workflows.get(workflow_id)
        if workflow is None:
            raise exceptions.NotFoundError(
                f"Workflow '{workflow_id}' not found in agent"
            )
        merged_rules = workflow.rules if workflow.rules.rules else agent_config.rules
        combined_skills = [*agent_config.skills, *workflow.skills]

        exec_mode = workflow.execution_mode
        model_id = workflow.model or (llm_defaults.smart if exec_mode == "loop" else "")
        return HarnessAgentConfig(
            execution_mode=exec_mode,
            model=model_id,
            description=workflow.description or agent_config.description,
            workflow_code=workflow.workflow_code,
            toolkits=workflow.toolkits,
            drivers=agent_config.drivers,
            skills=combined_skills,
            prompts=agent_config.prompts,
            system_prompt=(
                workflow.system_prompt or agent_config.instructions or SYSTEM_PROMPT
            ),
            feedback_enabled=workflow.feedback_enabled,
            codemode_enabled=workflow.codemode_enabled,
            usage_limits=workflow.usage_limits,
            procedural_guidance=workflow.procedural_guidance,
            rules=merged_rules,
            memory=MemoryConfig(),
        )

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

    async def get_toolkits(
        self, account: str, agent_id: str, workflow_id: str = "default"
    ) -> List[ToolkitConfig]:
        cfg = self._build_harness_config(self._get_agent(agent_id), workflow_id)
        return list(cfg.toolkits)

    async def get_skills(self, account: str, agent_id: str) -> List[AgentSkill]:
        return list(self._get_agent(agent_id).skills)

    async def get_workflow(
        self, account: str, agent_id: str, workflow_id: str
    ) -> WorkflowData:
        agent_config = self._get_agent(agent_id)
        if isinstance(agent_config, FlatAgentConfig):
            if workflow_id != "default":
                raise exceptions.NotFoundError("Workflow not found")
            return WorkflowData(
                id="default",
                name=agent_config.title or agent_id,
                description=agent_config.description,
                parameters=None,
                rules=agent_config.rules,
                execution_mode=agent_config.execution_mode,
                workflow_code=agent_config.workflow_code,
            )
        workflow = agent_config.workflows.get(workflow_id)
        if workflow is None:
            raise exceptions.NotFoundError("Workflow not found")
        return workflow.as_workflow_data(workflow_id)

    async def workflows_list(self, account: str, agent_id: str) -> List[WorkflowData]:
        agent_config = self._get_agent(agent_id)
        if isinstance(agent_config, FlatAgentConfig):
            return [await self.get_workflow(account, agent_id, "default")]
        return [
            workflow.as_workflow_data(workflow_id)
            for workflow_id, workflow in agent_config.workflows.items()
        ]

    async def get_agent_config_basic(
        self, account: str, agent_id: str
    ) -> HarnessAgentRecord:
        agent_config = self._get_agent(agent_id)
        is_flat = isinstance(agent_config, FlatAgentConfig)
        default_workflow = None if is_flat else agent_config.workflows.get("default")
        description = agent_config.description or (
            default_workflow.description if default_workflow else None
        )
        title = agent_config.title or agent_id
        return HarnessAgentRecord(
            account=account,
            agent_id=agent_id,
            memory=None,
            description=description,
            title=title,
            instructions=agent_config.system_prompt
            if is_flat
            else agent_config.instructions,
            created=_EPOCH,
            modified=_EPOCH,
        )

    async def get_agent_config(
        self,
        account: str,
        agent_id: str,
        internal_nucliadb_url: str | None = None,
        default_memory: bool = False,
        workflow_id: str = "default",
    ) -> HarnessAgentConfig:
        agent_config = self._get_agent(agent_id)
        built = self._build_harness_config(agent_config, workflow_id)
        active = await self.procedural_store.get_active_guidance_config(
            account, agent_id, workflow_id
        ) or await self.procedural_store.get_active_guidance_config(
            "standalone", agent_id, workflow_id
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
