import datetime
import json
from typing import Any, List
from uuid import UUID

import databases
import sentry_sdk
import sqlalchemy as sa
from cryptography.fernet import Fernet
from fastapi import UploadFile
from nucliadb_telemetry.utils import get_telemetry, init_telemetry
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql as pg_dialect
from sqlalchemy.dialects.postgresql import JSONB

from hyperforge.agent_configurations import HarnessAgentRecord, MCPExport
from hyperforge.configure import (
    GLOBAL_REGISTRY,
    get_driver_config_klass,
    get_toolkit_config_instance,
)
from hyperforge.database import metadata
from hyperforge.db import exceptions, logger
from hyperforge.db.encryption import (
    decrypt_data,
    decrypt_fields,
    encrypt_data,
    encrypt_fields,
    fernet_key_from_passphrase,
)
from hyperforge.db.procedural_storage import (
    PostgresHarnessAuditStore,
    PostgresProceduralGraphStore,
)
from hyperforge.db.servers import PostgresServerStore
from hyperforge.db.settings import DataManagerSettings
from hyperforge.driver import DriverConfig
from hyperforge.harness.config import (
    AgentConfiguration,
    HarnessAgentConfig,
    HarnessAgentExportV2,
    HarnessSettings,
    _export_union_adapter,
)
from hyperforge.harness_sdk import SYSTEM_PROMPT, AgentSkill, ToolkitConfig
from hyperforge.llm_config import llm_defaults
from hyperforge.models import MemoryConfig, NucliaDBMemoryConfig, Rules
from hyperforge.procedural import GuidanceRuntimeSettings
from hyperforge.prompts import PromptArgument, PromptConfig

SERVICE_NAME = "TASK_MANAGER"
EXPIRATION = 7 * 24


def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _decode_json_col(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


harness_agents = sa.Table(
    "harness_agents",
    metadata,
    sa.Column("account", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("agent_id", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("rules", JSONB, nullable=False),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.Column("memory", JSONB, nullable=False),
    sa.Column("description", sa.String, nullable=True),
    sa.Column("title", sa.String, nullable=True),
    sa.Column("instructions", sa.String, nullable=True),
    sa.Column("execution_mode", sa.String, nullable=False, server_default="loop"),
    sa.Column("harness_config", JSONB, nullable=False, server_default=sa.text("'{}'")),
    sa.Column("code", sa.Text, nullable=True),
    sa.Column("mcp", JSONB, nullable=True),
)

agent_toolkits = sa.Table(
    "agent_toolkits",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("agent_id", sa.String, nullable=False, index=True),
    sa.Column("namespace", sa.String, nullable=False),
    sa.Column("toolkit", sa.String, nullable=False),
    sa.Column("title", sa.String, nullable=True),
    sa.Column("lazy_load", sa.Boolean, nullable=False, default=False),
    sa.Column("ingest_skills", sa.Boolean, nullable=False, default=True),
    sa.Column("config", JSONB, nullable=False, default=dict),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        [
            "harness_agents.account",
            "harness_agents.agent_id",
        ],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account",
        "agent_id",
        "namespace",
        name="uq_agent_toolkits_namespace",
    ),
)

agent_skills = sa.Table(
    "agent_skills",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("agent_id", sa.String, nullable=False, index=True),
    sa.Column("skill_id", sa.String, nullable=False),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("description", sa.String, nullable=False),
    sa.Column("instructions", sa.Text, nullable=False),
    sa.Column("allowed_tools", JSONB, nullable=False, default=list),
    sa.Column("code_examples", JSONB, nullable=False, default=list),
    sa.Column("preload", sa.Boolean, nullable=False, default=False),
    sa.Column("meta", JSONB, nullable=True),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account", "agent_id", "skill_id", name="uq_agent_skills_skill_id"
    ),
)

harness_agent_prompts = sa.Table(
    "harness_agent_prompts",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("agent_id", sa.String, nullable=False, index=True),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("description", sa.String, nullable=False),
    sa.Column("prompt", sa.String, nullable=False),
    sa.Column("arguments", JSONB, nullable=True),
    sa.Column("icons", JSONB, nullable=True),
    sa.Column("meta", JSONB, nullable=True),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
)

sync_oauth_credentials = sa.Table(
    "sync_oauth_credentials",
    metadata,
    sa.Column("account", sa.String, primary_key=True, nullable=False),
    sa.Column("user_id", sa.String, primary_key=True, nullable=False),
    sa.Column("agent_id", sa.String, primary_key=True, nullable=False),
    sa.Column("provider", sa.String, primary_key=True, nullable=False),
    sa.Column("sync_config_id", sa.String, primary_key=True, nullable=False),
    sa.Column("encrypted_credentials", sa.Text, nullable=False),
    sa.Column(
        "created", sa.DateTime(timezone=True), nullable=False, default=sa.func.now()
    ),
    sa.Column(
        "modified",
        sa.DateTime(timezone=True),
        nullable=False,
        default=sa.func.now(),
        onupdate=sa.func.now(),
    ),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
)

harness_agent_drivers = sa.Table(
    "harness_agent_drivers",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False),
    sa.Column("agent_id", sa.String, nullable=False),
    sa.Column("driver", sa.String, nullable=False),
    sa.Column("provider", sa.String, nullable=False),
    sa.Column("identifier", sa.String, nullable=False),
    sa.Column("config", JSONB, nullable=False),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint("account", "agent_id", "identifier"),
)


def _split_toolkit_row(
    config: ToolkitConfig,
) -> tuple[str, str, str | None, bool, bool, dict[str, Any]]:
    dumped = config.model_dump()
    dumped.pop("id", None)
    provider = str(dumped.pop("toolkit"))
    namespace = str(dumped.pop("namespace", None) or provider)
    title = dumped.pop("title", None)
    lazy_load = bool(dumped.pop("lazy_load", False))
    ingest_skills = bool(dumped.pop("ingest_skills", True))
    return namespace, provider, title, lazy_load, ingest_skills, dumped


class AgentManager:
    settings: DataManagerSettings

    def __init__(
        self,
        database: databases.Database,
        settings: DataManagerSettings,
    ):
        self.database = database
        self.settings = settings
        self.procedural_store = PostgresProceduralGraphStore(database)
        self.audit_store = PostgresHarnessAuditStore(database)
        self.server_store = PostgresServerStore(database, self.ensure_agent_exists)

    @classmethod
    async def from_settings(
        cls,
        settings: DataManagerSettings,
    ):
        tracer_provider = get_telemetry(SERVICE_NAME)
        if tracer_provider:
            await init_telemetry(tracer_provider)

        database = databases.Database(settings.postgresql_dsn)
        return cls(database=database, settings=settings)

    async def initialize(self):
        await self.database.connect()

    async def finalize(self):
        await self.database.disconnect()

    async def get_sync_oauth_credentials(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        provider: str,
        sync_config_id: str,
    ) -> dict[str, str] | None:
        statement = sa.select(sync_oauth_credentials.c.encrypted_credentials).where(
            sync_oauth_credentials.c.account == account,
            sync_oauth_credentials.c.user_id == user_id,
            sync_oauth_credentials.c.agent_id == agent_id,
            sync_oauth_credentials.c.provider == provider,
            sync_oauth_credentials.c.sync_config_id == sync_config_id,
        )
        row = await self.database.fetch_one(statement)
        if row is None:
            return None

        try:
            credentials = json.loads(decrypt_data(row["encrypted_credentials"]))
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid stored Sync OAuth credentials") from exc
        if not isinstance(credentials, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in credentials.items()
        ):
            raise ValueError("Invalid stored Sync OAuth credentials")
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
        encrypted_credentials = encrypt_data(
            json.dumps(credentials, sort_keys=True, separators=(",", ":"))
        )
        statement = pg_dialect.insert(sync_oauth_credentials).values(
            account=account,
            user_id=user_id,
            agent_id=agent_id,
            provider=provider,
            sync_config_id=sync_config_id,
            encrypted_credentials=encrypted_credentials,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[
                sync_oauth_credentials.c.account,
                sync_oauth_credentials.c.user_id,
                sync_oauth_credentials.c.agent_id,
                sync_oauth_credentials.c.provider,
                sync_oauth_credentials.c.sync_config_id,
            ],
            set_={
                "encrypted_credentials": encrypted_credentials,
                "modified": sa.func.now(),
            },
        )
        await self.database.execute(statement)

    async def upsert_sync_oauth_credentials_batch(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        credentials_by_config: dict[str, tuple[str, dict[str, str]]],
    ) -> None:
        async with self.database.transaction():
            for sync_config_id, (
                provider,
                credentials,
            ) in credentials_by_config.items():
                await self.upsert_sync_oauth_credentials(
                    account=account,
                    user_id=user_id,
                    agent_id=agent_id,
                    provider=provider,
                    sync_config_id=sync_config_id,
                    credentials=credentials,
                )

    async def patch_driver(
        self,
        account: str,
        agent_id: str,
        driver: str,
        config: DriverConfig,
    ):
        try:
            previous_config = await self.get_driver(account, agent_id, driver)
        except exceptions.DriverNotFoundError:
            return
        updated_config: DriverConfig = update_driver_config(config, previous_config)
        statement = (
            harness_agent_drivers.update()
            .where(harness_agent_drivers.c.account == account)
            .where(harness_agent_drivers.c.agent_id == agent_id)
            .where(harness_agent_drivers.c.id == driver)
            .values(
                driver=updated_config.name,
                config=encrypt_fields(updated_config.config),
            )
        )
        await self.database.execute(statement)

    async def add_driver(
        self,
        agent_id: str,
        account: str,
        config: DriverConfig,
    ):
        statement = harness_agent_drivers.insert().values(
            account=account,
            agent_id=agent_id,
            driver=config.name,
            provider=config.provider,
            identifier=config.identifier,
            config=encrypt_fields(config.config),
        )
        result = await self.database.execute(statement)
        return str(result)

    async def delete_driver(self, account: str, agent_id: str, driver: str):
        statement = (
            harness_agent_drivers.delete()
            .where(harness_agent_drivers.c.account == account)
            .where(harness_agent_drivers.c.agent_id == agent_id)
            .where(harness_agent_drivers.c.id == driver)
        )
        await self.database.execute(statement)

    async def get_driver(
        self, account: str, agent_id: str, driver: str
    ) -> DriverConfig:
        statement = (
            harness_agent_drivers.select()
            .where(harness_agent_drivers.c.account == account)
            .where(harness_agent_drivers.c.agent_id == agent_id)
            .where(harness_agent_drivers.c.id == driver)
        )
        result = await self.database.fetch_one(statement)
        if result is None:
            raise exceptions.DriverNotFoundError()

        try:
            config_class = get_driver_config_klass(result["provider"])
        except Exception as e:
            logger.warning(
                f"Driver provider '{result['provider']}' is not registered, treating as not found"
            )
            sentry_sdk.capture_exception(e)
            raise exceptions.DriverNotFoundError()
        driver_config = config_class.model_validate(
            {
                "id": str(result["id"]),
                "name": result["driver"],
                "identifier": result["identifier"],
                "provider": result["provider"],
                "config": _decode_json_col(result["config"], {}),
            }
        )
        decrypt_fields(driver_config.config)
        return driver_config

    async def get_drivers(self, account: str, agent_id: str) -> List[DriverConfig]:
        statement = (
            harness_agent_drivers.select()
            .where(harness_agent_drivers.c.account == account)
            .where(harness_agent_drivers.c.agent_id == agent_id)
        )
        results = await self.database.fetch_all(statement)
        drivers = []
        for result in results:
            try:
                config_class = get_driver_config_klass(result["provider"])
            except Exception as e:
                logger.warning(
                    f"Skipping driver with unregistered provider '{result['provider']}' "
                    f"for agent {agent_id}"
                )
                sentry_sdk.capture_exception(e)
                continue
            driver = config_class.model_validate(
                {
                    "id": str(result["id"]),
                    "name": result["driver"],
                    "identifier": result["identifier"],
                    "provider": result["provider"],
                    "config": _decode_json_col(result["config"], {}),
                }
            )
            decrypt_fields(driver.config)
            drivers.append(driver)
        return drivers

    async def add_agent(
        self, account: str, agent_id: str, memory: MemoryConfig, rules: Rules
    ):
        statement = harness_agents.insert().values(
            account=account,
            agent_id=agent_id,
            rules=rules.model_dump(),
            memory=memory.model_dump(),
        )
        await self.database.execute(statement)

    async def delete_agent(self, account: str, agent_id: str):
        statement = (
            harness_agents.delete()
            .where(harness_agents.c.agent_id == agent_id)
            .where(harness_agents.c.account == account)
        )
        await self.database.execute(statement)

    async def ensure_agent_exists(self, account: str, agent_id: str) -> None:
        await self.get_agent_config_basic(account, agent_id)

    async def get_configuration(
        self, account: str, agent_id: str
    ) -> AgentConfiguration:
        row = await self._get_agent_row(account, agent_id)
        options = _decode_json_col(row["harness_config"], {})
        return AgentConfiguration.model_validate(
            {
                **{
                    name: value
                    for name, value in options.items()
                    if name in AgentConfiguration.model_fields
                },
                "title": row["title"],
                "description": row["description"],
                "execution_mode": row["execution_mode"],
                "model": options.get("model")
                or (llm_defaults.smart if row["execution_mode"] == "loop" else ""),
                "code": row["code"],
                "system_prompt": options.get("system_prompt")
                or row["instructions"]
                or SYSTEM_PROMPT,
                "rules": _decode_json_col(row["rules"], {"rules": []}),
                "mcp": _decode_json_col(row["mcp"], None),
            }
        )

    async def set_configuration(
        self, account: str, agent_id: str, config: AgentConfiguration
    ) -> None:
        await self.ensure_agent_exists(account, agent_id)
        options = config.model_dump(
            mode="json",
            exclude={
                "title",
                "description",
                "execution_mode",
                "code",
                "system_prompt",
                "rules",
                "mcp",
            },
        )
        await self.database.execute(
            harness_agents.update()
            .where(
                harness_agents.c.account == account,
                harness_agents.c.agent_id == agent_id,
            )
            .values(
                title=config.title,
                description=config.description,
                execution_mode=config.execution_mode,
                code=config.code,
                instructions=config.system_prompt,
                rules=config.rules.model_dump(mode="json"),
                harness_config=options,
                mcp=config.mcp.model_dump(mode="json") if config.mcp else None,
            )
        )

    async def get_mcp_export(self, account: str, agent_id: str) -> MCPExport | None:
        row = await self._get_agent_row(account, agent_id)
        export = _decode_json_col(row["mcp"], None)
        return MCPExport.model_validate(export) if export is not None else None

    # ------------------------------------------------------------------
    # Configuration toolkits
    # ------------------------------------------------------------------

    async def add_toolkit(
        self,
        *,
        account: str,
        agent_id: str,
        toolkit: ToolkitConfig,
    ) -> str:
        await self.ensure_agent_exists(account, agent_id)
        namespace, provider, title, lazy_load, ingest_skills, cfg = _split_toolkit_row(
            toolkit
        )
        stmt = agent_toolkits.insert().values(
            account=account,
            agent_id=agent_id,
            namespace=namespace,
            toolkit=provider,
            title=title,
            lazy_load=lazy_load,
            ingest_skills=ingest_skills,
            config=cfg,
        )
        res = await self.database.execute(stmt)
        return str(res)

    async def patch_toolkit(
        self,
        *,
        account: str,
        agent_id: str,
        toolkit_id: str | UUID,
        toolkit: ToolkitConfig,
    ) -> None:
        await self.ensure_agent_exists(account, agent_id)
        namespace, provider, title, lazy_load, ingest_skills, cfg = _split_toolkit_row(
            toolkit
        )
        stmt = (
            agent_toolkits.update()
            .where(
                agent_toolkits.c.id == str(toolkit_id),
                agent_toolkits.c.account == account,
                agent_toolkits.c.agent_id == agent_id,
            )
            .values(
                namespace=namespace,
                toolkit=provider,
                title=title,
                lazy_load=lazy_load,
                ingest_skills=ingest_skills,
                config=cfg,
            )
        )
        await self.database.execute(stmt)

    async def delete_toolkit(
        self,
        *,
        account: str,
        agent_id: str,
        toolkit_id: str | UUID,
    ) -> None:
        await self.ensure_agent_exists(account, agent_id)
        stmt = agent_toolkits.delete().where(
            agent_toolkits.c.id == str(toolkit_id),
            agent_toolkits.c.account == account,
            agent_toolkits.c.agent_id == agent_id,
        )
        await self.database.execute(stmt)

    async def get_toolkits(
        self,
        account: str,
        agent_id: str,
    ) -> List[ToolkitConfig]:
        await self.ensure_agent_exists(account, agent_id)
        stmt = (
            agent_toolkits.select()
            .where(
                agent_toolkits.c.account == account,
                agent_toolkits.c.agent_id == agent_id,
            )
            .order_by(agent_toolkits.c.created.asc())
        )
        rows = await self.database.fetch_all(stmt)
        toolkits: list[ToolkitConfig] = []
        for row in rows:
            raw_cfg = _decode_json_col(row["config"], {})
            merged = {
                **raw_cfg,
                "id": str(row["id"]),
                "toolkit": row["toolkit"],
                "namespace": row["namespace"],
                "title": row["title"],
                "lazy_load": row["lazy_load"],
                "ingest_skills": row["ingest_skills"],
            }
            try:
                toolkits.append(get_toolkit_config_instance(merged))
            except Exception as exc:
                logger.warning(
                    "Skipping unregistered toolkit %r for agent %s",
                    row["toolkit"],
                    agent_id,
                )
                sentry_sdk.capture_exception(exc)
        return toolkits

    # ------------------------------------------------------------------
    # Agent Skills CRUD
    # ------------------------------------------------------------------

    async def add_skill(self, *, account: str, agent_id: str, skill: AgentSkill) -> str:
        meta_payload = {
            "license": skill.license,
            "compatibility": skill.compatibility,
            "metadata": dict(skill.metadata),
            "resources": dict(skill.resources),
        }
        stmt = agent_skills.insert().values(
            account=account,
            agent_id=agent_id,
            skill_id=skill.name,
            name=skill.name,
            description=skill.description,
            instructions=skill.instructions,
            allowed_tools=list(skill.allowed_tools),
            code_examples=list(skill.code_examples),
            preload=skill.preload,
            meta=meta_payload,
        )
        res = await self.database.execute(stmt)
        return str(res)

    async def patch_skill(
        self,
        *,
        account: str,
        agent_id: str,
        skill_id: str,
        skill: AgentSkill,
    ) -> None:
        meta_payload = {
            "license": skill.license,
            "compatibility": skill.compatibility,
            "metadata": dict(skill.metadata),
            "resources": dict(skill.resources),
        }
        stmt = (
            agent_skills.update()
            .where(
                agent_skills.c.account == account,
                agent_skills.c.agent_id == agent_id,
                agent_skills.c.skill_id == skill_id,
            )
            .values(
                skill_id=skill.name,
                name=skill.name,
                description=skill.description,
                instructions=skill.instructions,
                allowed_tools=list(skill.allowed_tools),
                code_examples=list(skill.code_examples),
                preload=skill.preload,
                meta=meta_payload,
            )
        )
        await self.database.execute(stmt)

    async def delete_skill(self, *, account: str, agent_id: str, skill_id: str) -> None:
        stmt = agent_skills.delete().where(
            agent_skills.c.account == account,
            agent_skills.c.agent_id == agent_id,
            agent_skills.c.skill_id == skill_id,
        )
        await self.database.execute(stmt)

    async def get_skills(self, account: str, agent_id: str) -> List[AgentSkill]:
        from hyperforge.harness_sdk.skills import slugify_skill_name

        stmt = (
            agent_skills.select()
            .where(
                agent_skills.c.account == account,
                agent_skills.c.agent_id == agent_id,
            )
            .order_by(agent_skills.c.created.asc())
        )
        rows = await self.database.fetch_all(stmt)
        result: list[AgentSkill] = []
        for row in rows:
            raw_meta = _decode_json_col(row["meta"], {})
            meta_dict = raw_meta if isinstance(raw_meta, dict) else {}
            result.append(
                AgentSkill(
                    name=slugify_skill_name(str(row["skill_id"] or row["name"])),
                    description=row["description"],
                    instructions=row["instructions"],
                    license=meta_dict.get("license"),
                    compatibility=meta_dict.get("compatibility"),
                    metadata=meta_dict.get("metadata") or {},
                    allowed_tools=tuple(_decode_json_col(row["allowed_tools"], [])),
                    resources=meta_dict.get("resources") or {},
                    code_examples=tuple(_decode_json_col(row["code_examples"], [])),
                    preload=bool(row["preload"]),
                )
            )
        return result

    # ------------------------------------------------------------------
    # Unified Runtime Config Loading
    # ------------------------------------------------------------------

    async def _get_agent_row(self, account: str, agent_id: str):
        row = await self.database.fetch_one(
            harness_agents.select().where(
                harness_agents.c.account == account,
                harness_agents.c.agent_id == agent_id,
            )
        )
        if row is None:
            raise exceptions.NotFoundError("Agent config not found")
        return row

    async def get_agent_config_basic(
        self, account: str, agent_id: str
    ) -> HarnessAgentRecord:
        result = await self._get_agent_row(account, agent_id)
        return HarnessAgentRecord(
            account=result["account"],
            agent_id=result["agent_id"],
            description=result["description"],
            memory=_decode_json_col(result["memory"], None),
            title=result["title"],
            instructions=result["instructions"],
            created=result["created"],
            modified=result["modified"],
        )

    async def get_agent_config(
        self,
        account: str,
        agent_id: str,
        internal_nucliadb_url: str | None = None,
        default_memory: bool = False,
    ) -> HarnessAgentConfig:
        agent_row = await self._get_agent_row(account, agent_id)
        drivers = await self.get_drivers(account, agent_id)
        toolkits = await self.get_toolkits(account, agent_id)
        stored_skills = await self.get_skills(account, agent_id)
        prompts = await self.get_prompts(agent_id, account)

        agent_rules = Rules.model_validate(
            _decode_json_col(agent_row["rules"], {"rules": []})
        )
        if default_memory:
            memory = MemoryConfig()
        else:
            raw_mem = _decode_json_col(agent_row["memory"], None)
            memory = (
                MemoryConfig.model_validate(raw_mem)
                if raw_mem is not None
                else MemoryConfig(
                    nucliadb=NucliaDBMemoryConfig(
                        url=internal_nucliadb_url, kbid=agent_id, internal=True
                    )
                )
                if internal_nucliadb_url is not None
                else MemoryConfig()
            )

        harness_settings = dict(_decode_json_col(agent_row["harness_config"], {}))
        enabled_skill_ids = set(harness_settings.pop("enabled_skills", []) or [])
        skills_by_name: dict[str, AgentSkill] = {s.name: s for s in stored_skills}
        for sid in enabled_skill_ids:
            reg_entry = GLOBAL_REGISTRY.skills.get(sid)
            if (
                reg_entry
                and reg_entry.skill is not None
                and reg_entry.skill.name not in skills_by_name
            ):
                skills_by_name[reg_entry.skill.name] = reg_entry.skill

        execution_mode = agent_row["execution_mode"] or "loop"
        model_id = str(harness_settings.pop("model", "") or "")
        if execution_mode == "loop" and not model_id:
            model_id = llm_defaults.smart

        system_prompt = str(
            harness_settings.pop("system_prompt", None)
            or agent_row["instructions"]
            or SYSTEM_PROMPT
        )

        active_pg = None
        try:
            active_pg = await self.procedural_store.get_active_guidance_config(
                account, agent_id, "default"
            )
        except Exception:
            active_pg = None

        if (
            active_pg is not None
            and harness_settings.get("procedural_guidance") is None
        ):
            pg_ver, pg_cfg = active_pg
            harness_settings["procedural_guidance"] = pg_cfg
            harness_settings["procedural_graph_version_id"] = pg_ver.id

        return HarnessAgentConfig.model_validate(
            {
                "execution_mode": execution_mode,
                "model": model_id,
                "description": agent_row["description"],
                "code": agent_row["code"],
                "toolkits": toolkits,
                "drivers": drivers,
                "skills": list(skills_by_name.values()),
                "prompts": prompts,
                "system_prompt": system_prompt,
                "rules": agent_rules,
                "memory": memory,
                **harness_settings,
            }
        )

    async def set_rules(self, agent_id: str, account: str, rules: Rules):
        statement = (
            harness_agents.update()
            .values(rules=rules.model_dump())
            .where(harness_agents.c.account == account)
            .where(harness_agents.c.agent_id == agent_id)
        )
        await self.database.execute(statement)

    async def add_prompt(
        self, agent_id: str, account: str, prompt: PromptConfig
    ) -> str:
        statement = harness_agent_prompts.insert().values(
            account=account,
            agent_id=agent_id,
            name=prompt.name,
            prompt=prompt.prompt,
            description=prompt.description,
            arguments=(
                [x.model_dump() for x in prompt.arguments]
                if prompt.arguments is not None
                else None
            ),
            icons=prompt.icons,
            meta=prompt.meta,
        )
        result = await self.database.execute(statement)
        return str(result)

    async def set_prompt(
        self, agent_id: str, account: str, prompt_id: str, prompt: PromptConfig
    ):
        statement = (
            harness_agent_prompts.update()
            .values(
                name=prompt.name,
                description=prompt.description,
                prompt=prompt.prompt,
                arguments=(
                    [x.model_dump() for x in prompt.arguments]
                    if prompt.arguments is not None
                    else None
                ),
                icons=prompt.icons,
                meta=prompt.meta,
            )
            .where(harness_agent_prompts.c.account == account)
            .where(harness_agent_prompts.c.agent_id == agent_id)
            .where(harness_agent_prompts.c.id == prompt_id)
        )
        await self.database.execute(statement)

    async def delete_prompt(self, agent_id: str, account: str, prompt_id: str):
        statement = (
            harness_agent_prompts.delete()
            .where(harness_agent_prompts.c.account == account)
            .where(harness_agent_prompts.c.agent_id == agent_id)
            .where(harness_agent_prompts.c.id == prompt_id)
        )
        await self.database.execute(statement)

    async def get_prompt(
        self, agent_id: str, account: str, prompt_id: str
    ) -> PromptConfig:
        statement = (
            harness_agent_prompts.select()
            .where(harness_agent_prompts.c.account == account)
            .where(harness_agent_prompts.c.agent_id == agent_id)
            .where(harness_agent_prompts.c.id == prompt_id)
        )
        result = await self.database.fetch_one(statement)
        if result is None:
            raise exceptions.NotFoundError("Prompt not found")

        raw_args = _decode_json_col(result["arguments"], None)
        return PromptConfig(
            name=result["name"],
            description=result["description"],
            prompt=result["prompt"],
            arguments=(
                [PromptArgument.model_validate(arg) for arg in raw_args]
                if raw_args is not None
                else None
            ),
            icons=_decode_json_col(result["icons"], None),
            meta=_decode_json_col(result["meta"], None),
            prompt_id=str(result["id"]),
        )

    async def get_prompts(self, agent_id: str, account: str) -> List[PromptConfig]:
        statement = (
            harness_agent_prompts.select()
            .where(harness_agent_prompts.c.account == account)
            .where(harness_agent_prompts.c.agent_id == agent_id)
        )
        result = await self.database.fetch_all(statement)
        prompts = []
        for row in result:
            raw_args = _decode_json_col(row["arguments"], None)
            prompts.append(
                PromptConfig(
                    name=row["name"],
                    description=row["description"],
                    prompt=row["prompt"],
                    arguments=(
                        [PromptArgument.model_validate(arg) for arg in raw_args]
                        if raw_args is not None
                        else None
                    ),
                    icons=_decode_json_col(row["icons"], None),
                    meta=_decode_json_col(row["meta"], None),
                    prompt_id=str(row["id"]),
                )
            )
        return prompts

    async def get_memory(
        self,
        account: str,
        agent_id: str,
        internal_nucliadb_url: str | None = None,
    ) -> MemoryConfig:
        agent_row = await self._get_agent_row(account, agent_id)
        raw_mem = _decode_json_col(agent_row["memory"], None)
        if raw_mem is not None:
            return MemoryConfig.model_validate(raw_mem)
        if internal_nucliadb_url is not None:
            return MemoryConfig(
                nucliadb=NucliaDBMemoryConfig(
                    url=internal_nucliadb_url, kbid=agent_id, internal=True
                )
            )
        return MemoryConfig()

    async def set_memory(self, agent_id: str, account: str, memory: MemoryConfig):
        await self.ensure_agent_exists(account, agent_id)
        statement = (
            harness_agents.update()
            .values(memory=memory.model_dump())
            .where(harness_agents.c.account == account)
            .where(harness_agents.c.agent_id == agent_id)
        )
        await self.database.execute(statement)

    async def get_rules(self, account: str, agent_id: str) -> Rules:
        statement = (
            harness_agents.select()
            .where(harness_agents.c.account == account)
            .where(harness_agents.c.agent_id == agent_id)
        )
        result = await self.database.fetch_one(statement)
        if result is None:
            return Rules(rules=[])
        return Rules.model_validate(_decode_json_col(result["rules"], {"rules": []}))

    # ------------------------------------------------------------------
    # Export / Import (V2 native Harness format)
    # ------------------------------------------------------------------

    async def export(
        self, account: str, agent_id: str, passphrase: str
    ) -> tuple[bytes, str | None]:
        if len(passphrase) < 16:
            raise Exception("Passphrase too short, minimum 16 characters required")
        export_model = HarnessAgentExportV2(
            agent_config=await self.get_agent_config(
                account, agent_id, default_memory=True
            ),
            mcp=await self.get_mcp_export(account, agent_id),
            skills=await self.get_skills(account, agent_id),
            prompts=await self.get_prompts(agent_id, account),
        )
        export_bytes = export_model.model_dump_json().encode("utf-8")
        key, salt = fernet_key_from_passphrase(passphrase, None)
        fernet = Fernet(key)
        try:
            encrypted_bytes = salt + fernet.encrypt(export_bytes)
        except Exception as exc:
            logger.exception("Error encrypting agent export")
            raise Exception("Error encrypting export") from exc

        return encrypted_bytes, None

    async def import_config(
        self,
        account: str,
        agent_id: str,
        import_file: UploadFile,
        passphrase: str,
        overwrite: bool,
    ):
        salt = await import_file.read(16)
        key, _ = fernet_key_from_passphrase(passphrase, salt)
        fernet = Fernet(key)
        import_bytes = bytearray()
        while True:
            chunk = await import_file.read(self.settings.export_read_chunk_size)
            if not chunk:
                break
            import_bytes.extend(chunk)
            if len(import_bytes) > self.settings.export_read_max_size:
                await import_file.close()
                raise exceptions.ParseExportError("Import file too large")
        await import_file.close()

        try:
            decrypted_bytes = fernet.decrypt(bytes(import_bytes))
        except Exception as e:
            raise exceptions.ExportEncryptionError from e

        try:
            parsed_export = _export_union_adapter().validate_json(
                decrypted_bytes.decode("utf-8")
            )
        except ValidationError as e:
            raise exceptions.ParseExportError from e

        config = parsed_export.single_configuration()
        if config is None:
            raise exceptions.ParseExportError(
                "Export must contain exactly one agent configuration"
            )

        async with self.database.transaction():
            destination_agent_config = await self.get_agent_config(
                account, agent_id, default_memory=True
            )
            if not destination_agent_config.is_empty():
                if not overwrite:
                    raise exceptions.InvalidTargetAgentError()
                await self.delete_agent(account=account, agent_id=agent_id)
                await self.add_agent(
                    account=account,
                    agent_id=agent_id,
                    memory=MemoryConfig(),
                    rules=Rules(rules=[]),
                )
            await self._import_v2(account, agent_id, parsed_export, config)

    async def _import_v2(
        self,
        account: str,
        agent_id: str,
        parsed: HarnessAgentExportV2,
        config: HarnessAgentConfig,
    ) -> None:
        try:
            settings = config.model_dump(include=set(HarnessSettings.model_fields))
            await self.set_configuration(
                account, agent_id, AgentConfiguration(**settings, mcp=parsed.mcp)
            )
            for toolkit in config.toolkits:
                await self.add_toolkit(
                    account=account, agent_id=agent_id, toolkit=toolkit
                )
            if config.procedural_guidance is not None:
                await self.procedural_store.upsert_settings(
                    account,
                    agent_id,
                    "default",
                    guidance_settings=GuidanceRuntimeSettings.from_guidance_config(
                        config.procedural_guidance
                    ),
                )
                await self.procedural_store.create_version(
                    account,
                    agent_id,
                    "default",
                    config.procedural_guidance.graph,
                    status="active",
                    source="import",
                    promote=True,
                )
            for driver in config.drivers:
                await self.add_driver(agent_id=agent_id, account=account, config=driver)
            for skill in parsed.skills:
                await self.add_skill(account=account, agent_id=agent_id, skill=skill)
            for prompt in parsed.prompts:
                await self.add_prompt(agent_id=agent_id, account=account, prompt=prompt)
        except Exception as exc:
            raise exceptions.ParseExportError(
                "Failed to import Harness agent configuration"
            ) from exc


def update_driver_config(
    config: DriverConfig, previous_config: DriverConfig
) -> DriverConfig:
    desired_configuration = config.model_dump(exclude_unset=True)
    updated_configuration = previous_config.model_dump()
    return config.__class__(**deep_update(updated_configuration, desired_configuration))


def deep_update(original: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if (
            key in original
            and isinstance(original[key], dict)
            and isinstance(value, dict)
        ):
            deep_update(original[key], value)
        else:
            original[key] = value
    return original
