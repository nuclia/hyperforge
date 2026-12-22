"""PostgreSQL and in-memory persistence stores for MCP Servers and A2A Servers."""

from __future__ import annotations

import copy
import datetime
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import databases
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql as pg_dialect
from sqlalchemy.dialects.postgresql import JSONB

from hyperforge.configure import get_driver_config_klass
from hyperforge.database import metadata
from hyperforge.db import exceptions, logger
from hyperforge.db.encryption import (
    decrypt_fields,
    dump_without_encrypted_fields,
    encrypt_fields,
)
from hyperforge.driver import DriverConfig
from hyperforge.prompts import PromptArgument
from hyperforge.servers.models import (
    A2AServerCreate,
    A2AServerRecord,
    A2AServerSkill,
    A2AServerUpdate,
    MCPAgentTool,
    MCPAgentToolParameter,
    MCPExposedToolkit,
    MCPServerCreate,
    MCPServerParameter,
    MCPServerPrompt,
    MCPServerRecord,
    MCPServerUpdate,
    _validate_a2a_skills,
    _validate_mcp_collections,
    slugify_server_id,
)

AgentExistsFn = Callable[[str, str], Awaitable[None]]


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _decode_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _redact_driver(drv: DriverConfig[Any]) -> dict[str, Any]:
    return dump_without_encrypted_fields(drv)["config"]


# ---------------------------------------------------------------------------
# SQLAlchemy Tables
# ---------------------------------------------------------------------------

mcp_servers = sa.Table(
    "mcp_servers",
    metadata,
    sa.Column("account", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("server_id", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("description", sa.String, nullable=True),
    sa.Column("instructions", sa.Text, nullable=True),
    sa.Column("version", sa.String, nullable=False, server_default="1.0.0"),
    sa.Column("enabled", sa.Boolean, nullable=False, server_default=sa.true()),
    sa.Column("parameters", JSONB, nullable=False, default=list),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
)

mcp_server_prompts = sa.Table(
    "mcp_server_prompts",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("server_id", sa.String, nullable=False, index=True),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("description", sa.String, nullable=False),
    sa.Column("prompt", sa.Text, nullable=False),
    sa.Column("arguments", JSONB, nullable=True),
    sa.Column("icons", JSONB, nullable=True),
    sa.Column("meta", JSONB, nullable=True),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "server_id"],
        ["mcp_servers.account", "mcp_servers.server_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account", "server_id", "name", name="uq_mcp_server_prompts_name"
    ),
)

mcp_server_drivers = sa.Table(
    "mcp_server_drivers",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("server_id", sa.String, nullable=False, index=True),
    sa.Column("driver", sa.String, nullable=False),
    sa.Column("provider", sa.String, nullable=False),
    sa.Column("identifier", sa.String, nullable=False),
    sa.Column("config", JSONB, nullable=False),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "server_id"],
        ["mcp_servers.account", "mcp_servers.server_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account", "server_id", "identifier", name="uq_mcp_server_drivers_identifier"
    ),
)

mcp_server_toolkits = sa.Table(
    "mcp_server_toolkits",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("server_id", sa.String, nullable=False, index=True),
    sa.Column("namespace", sa.String, nullable=False),
    sa.Column("toolkit", sa.String, nullable=False),
    sa.Column("title", sa.String, nullable=True),
    sa.Column("source_agent_id", sa.String, nullable=True),
    sa.Column("config", JSONB, nullable=False, default=dict),
    sa.Column("enabled_tools", JSONB, nullable=True),
    sa.Column("disabled_tools", JSONB, nullable=False, default=list),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "server_id"],
        ["mcp_servers.account", "mcp_servers.server_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account", "server_id", "namespace", name="uq_mcp_server_toolkits_namespace"
    ),
)

mcp_server_agent_tools = sa.Table(
    "mcp_server_agent_tools",
    metadata,
    sa.Column(
        "id",
        pg_dialect.UUID,
        primary_key=True,
        server_default=sa.func.uuid_generate_v4(),
    ),
    sa.Column("account", sa.String, nullable=False, index=True),
    sa.Column("server_id", sa.String, nullable=False, index=True),
    sa.Column("tool_name", sa.String, nullable=False),
    sa.Column("description", sa.Text, nullable=False, server_default=""),
    sa.Column("agent_id", sa.String, nullable=False),
    sa.Column("parameters", JSONB, nullable=True),
    sa.Column("input_schema", JSONB, nullable=True),
    sa.Column("question_template", sa.Text, nullable=True),
    sa.Column("context_mapping", sa.String, nullable=False, server_default="all"),
    sa.Column("context_parameters", JSONB, nullable=False, default=list),
    sa.Column("session_mode", sa.String, nullable=False, server_default="mcp_session"),
    sa.Column("fixed_session_id", sa.String, nullable=True),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "server_id"],
        ["mcp_servers.account", "mcp_servers.server_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.UniqueConstraint(
        "account", "server_id", "tool_name", name="uq_mcp_server_agent_tools_name"
    ),
)

a2a_servers = sa.Table(
    "a2a_servers",
    metadata,
    sa.Column("account", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("server_id", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("description", sa.Text, nullable=False, server_default=""),
    sa.Column("version", sa.String, nullable=False, server_default="1.0.0"),
    sa.Column("enabled", sa.Boolean, nullable=False, server_default=sa.true()),
    sa.Column(
        "provider_organization", sa.String, nullable=False, server_default="Nuclia"
    ),
    sa.Column(
        "provider_url",
        sa.String,
        nullable=False,
        server_default="https://nuclia.com",
    ),
    sa.Column("default_input_modes", JSONB, nullable=False, default=list),
    sa.Column("default_output_modes", JSONB, nullable=False, default=list),
    sa.Column("default_skill_id", sa.String, nullable=True),
    sa.Column("allowed_forwarded_headers", JSONB, nullable=False, default=list),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
)

a2a_server_skills = sa.Table(
    "a2a_server_skills",
    metadata,
    sa.Column("account", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("server_id", sa.String, primary_key=True, nullable=False, index=True),
    sa.Column("skill_id", sa.String, primary_key=True, nullable=False),
    sa.Column("agent_id", sa.String, nullable=False),
    sa.Column("name", sa.String, nullable=True),
    sa.Column("description", sa.Text, nullable=True),
    sa.Column("tags", JSONB, nullable=False, default=list),
    sa.Column("examples", JSONB, nullable=False, default=list),
    sa.Column("input_modes", JSONB, nullable=False, default=list),
    sa.Column("output_modes", JSONB, nullable=False, default=list),
    sa.Column("default_arguments", JSONB, nullable=False, default=dict),
    sa.Column("enabled", sa.Boolean, nullable=False, server_default=sa.true()),
    sa.Column("created", sa.DateTime, default=sa.func.now()),
    sa.Column("modified", sa.DateTime, onupdate=sa.func.now()),
    sa.ForeignKeyConstraint(
        ["account", "server_id"],
        ["a2a_servers.account", "a2a_servers.server_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
    sa.ForeignKeyConstraint(
        ["account", "agent_id"],
        ["harness_agents.account", "harness_agents.agent_id"],
        onupdate="CASCADE",
        ondelete="CASCADE",
    ),
)


# ---------------------------------------------------------------------------
# Protocol & Shared Validation Helpers
# ---------------------------------------------------------------------------


class ServerStoreProtocol(Protocol):
    # MCP Servers
    async def list_mcp_servers(
        self, account: str, *, redact_drivers: bool = True
    ) -> list[MCPServerRecord]: ...

    async def get_mcp_server(
        self, account: str, server_id: str, *, redact_drivers: bool = False
    ) -> MCPServerRecord: ...

    async def create_mcp_server(
        self, account: str, payload: MCPServerCreate
    ) -> MCPServerRecord: ...

    async def update_mcp_server(
        self, account: str, server_id: str, payload: MCPServerUpdate
    ) -> MCPServerRecord: ...

    async def delete_mcp_server(self, account: str, server_id: str) -> None: ...

    async def add_mcp_prompt(
        self, account: str, server_id: str, prompt: MCPServerPrompt
    ) -> MCPServerRecord: ...

    async def update_mcp_prompt(
        self,
        account: str,
        server_id: str,
        prompt_id_or_name: str,
        prompt: MCPServerPrompt,
    ) -> MCPServerRecord: ...

    async def delete_mcp_prompt(
        self, account: str, server_id: str, prompt_id_or_name: str
    ) -> MCPServerRecord: ...

    async def add_mcp_toolkit(
        self, account: str, server_id: str, toolkit: MCPExposedToolkit
    ) -> MCPServerRecord: ...

    async def update_mcp_toolkit(
        self,
        account: str,
        server_id: str,
        toolkit_id_or_ns: str,
        toolkit: MCPExposedToolkit,
    ) -> MCPServerRecord: ...

    async def delete_mcp_toolkit(
        self, account: str, server_id: str, toolkit_id_or_ns: str
    ) -> MCPServerRecord: ...

    async def add_mcp_agent_tool(
        self, account: str, server_id: str, agent_tool: MCPAgentTool
    ) -> MCPServerRecord: ...

    async def update_mcp_agent_tool(
        self,
        account: str,
        server_id: str,
        tool_id_or_name: str,
        agent_tool: MCPAgentTool,
    ) -> MCPServerRecord: ...

    async def delete_mcp_agent_tool(
        self, account: str, server_id: str, tool_id_or_name: str
    ) -> MCPServerRecord: ...

    async def add_mcp_driver(
        self, account: str, server_id: str, driver: DriverConfig[Any]
    ) -> MCPServerRecord: ...

    async def delete_mcp_driver(
        self, account: str, server_id: str, driver_id_or_identifier: str
    ) -> MCPServerRecord: ...

    # A2A Servers
    async def list_a2a_servers(self, account: str) -> list[A2AServerRecord]: ...

    async def get_a2a_server(self, account: str, server_id: str) -> A2AServerRecord: ...

    async def create_a2a_server(
        self, account: str, payload: A2AServerCreate
    ) -> A2AServerRecord: ...

    async def update_a2a_server(
        self, account: str, server_id: str, payload: A2AServerUpdate
    ) -> A2AServerRecord: ...

    async def delete_a2a_server(self, account: str, server_id: str) -> None: ...

    async def upsert_a2a_skill(
        self, account: str, server_id: str, skill: A2AServerSkill
    ) -> A2AServerRecord: ...

    async def delete_a2a_skill(
        self, account: str, server_id: str, skill_id: str
    ) -> A2AServerRecord: ...


async def _validate_mcp_references(
    account: str,
    toolkits: list[MCPExposedToolkit],
    agent_tools: list[MCPAgentTool],
    ensure_agent_exists: AgentExistsFn,
) -> None:
    for tk in toolkits:
        tk.to_toolkit_config()
        if tk.source_agent_id:
            try:
                await ensure_agent_exists(account, tk.source_agent_id)
            except exceptions.NotFoundError as exc:
                raise exceptions.InvalidTargetAgentError(
                    f"Source agent {tk.source_agent_id!r} for toolkit {tk.effective_namespace()!r} does not exist"
                ) from exc
    for at in agent_tools:
        try:
            await ensure_agent_exists(account, at.agent_id)
        except exceptions.NotFoundError as exc:
            raise exceptions.InvalidTargetAgentError(
                f"Target agent {at.agent_id!r} for tool {at.tool_name!r} does not exist"
            ) from exc


async def _validate_a2a_references(
    account: str,
    skills: list[A2AServerSkill],
    ensure_agent_exists: AgentExistsFn,
) -> None:
    for skill in skills:
        try:
            await ensure_agent_exists(account, skill.agent_id)
        except exceptions.NotFoundError as exc:
            raise exceptions.InvalidTargetAgentError(
                f"Target agent {skill.agent_id!r} for skill {skill.id!r} does not exist"
            ) from exc


class _BaseSubresourceMixin:
    """Shared sub-resource mutation logic built atop get/update server primitives."""

    async def get_mcp_server(
        self, account: str, server_id: str, *, redact_drivers: bool = False
    ) -> MCPServerRecord:
        raise NotImplementedError

    async def update_mcp_server(
        self, account: str, server_id: str, payload: MCPServerUpdate
    ) -> MCPServerRecord:
        raise NotImplementedError

    async def get_a2a_server(self, account: str, server_id: str) -> A2AServerRecord:
        raise NotImplementedError

    async def update_a2a_server(
        self, account: str, server_id: str, payload: A2AServerUpdate
    ) -> A2AServerRecord:
        raise NotImplementedError

    async def add_mcp_prompt(
        self, account: str, server_id: str, prompt: MCPServerPrompt
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        if any(p.name == prompt.name for p in record.prompts):
            raise exceptions.ConflictError(
                f"Prompt {prompt.name!r} already exists on MCP server {server_id!r}"
            )
        new_prompt = prompt.model_copy(
            update={"prompt_id": prompt.prompt_id or str(uuid.uuid4())}
        )
        return await self.update_mcp_server(
            account,
            server_id,
            MCPServerUpdate(prompts=[*record.prompts, new_prompt]),
        )

    async def update_mcp_prompt(
        self,
        account: str,
        server_id: str,
        prompt_id_or_name: str,
        prompt: MCPServerPrompt,
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        updated: list[MCPServerPrompt] = []
        found = False
        for existing in record.prompts:
            if (
                existing.prompt_id == prompt_id_or_name
                or existing.name == prompt_id_or_name
            ):
                updated.append(
                    prompt.model_copy(
                        update={"prompt_id": existing.prompt_id or str(uuid.uuid4())}
                    )
                )
                found = True
            else:
                updated.append(existing)
        if not found:
            raise exceptions.NotFoundError(
                f"Prompt {prompt_id_or_name!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(prompts=updated)
        )

    async def delete_mcp_prompt(
        self, account: str, server_id: str, prompt_id_or_name: str
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        remaining = [
            p
            for p in record.prompts
            if p.prompt_id != prompt_id_or_name and p.name != prompt_id_or_name
        ]
        if len(remaining) == len(record.prompts):
            raise exceptions.NotFoundError(
                f"Prompt {prompt_id_or_name!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(prompts=remaining)
        )

    async def add_mcp_toolkit(
        self, account: str, server_id: str, toolkit: MCPExposedToolkit
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        if any(
            tk.effective_namespace() == toolkit.effective_namespace()
            for tk in record.toolkits
        ):
            raise exceptions.ConflictError(
                f"Toolkit namespace {toolkit.effective_namespace()!r} already exists on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account,
            server_id,
            MCPServerUpdate(toolkits=[*record.toolkits, toolkit]),
        )

    async def update_mcp_toolkit(
        self,
        account: str,
        server_id: str,
        toolkit_id_or_ns: str,
        toolkit: MCPExposedToolkit,
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        updated: list[MCPExposedToolkit] = []
        found = False
        for existing in record.toolkits:
            if (
                existing.id == toolkit_id_or_ns
                or existing.effective_namespace() == toolkit_id_or_ns
            ):
                updated.append(toolkit.model_copy(update={"id": existing.id}))
                found = True
            else:
                updated.append(existing)
        if not found:
            raise exceptions.NotFoundError(
                f"Toolkit {toolkit_id_or_ns!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(toolkits=updated)
        )

    async def delete_mcp_toolkit(
        self, account: str, server_id: str, toolkit_id_or_ns: str
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        remaining = [
            tk
            for tk in record.toolkits
            if tk.id != toolkit_id_or_ns
            and tk.effective_namespace() != toolkit_id_or_ns
        ]
        if len(remaining) == len(record.toolkits):
            raise exceptions.NotFoundError(
                f"Toolkit {toolkit_id_or_ns!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(toolkits=remaining)
        )

    async def add_mcp_agent_tool(
        self, account: str, server_id: str, agent_tool: MCPAgentTool
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        if any(at.tool_name == agent_tool.tool_name for at in record.agent_tools):
            raise exceptions.ConflictError(
                f"Agent tool {agent_tool.tool_name!r} already exists on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account,
            server_id,
            MCPServerUpdate(agent_tools=[*record.agent_tools, agent_tool]),
        )

    async def update_mcp_agent_tool(
        self,
        account: str,
        server_id: str,
        tool_id_or_name: str,
        agent_tool: MCPAgentTool,
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        updated: list[MCPAgentTool] = []
        found = False
        for existing in record.agent_tools:
            if existing.id == tool_id_or_name or existing.tool_name == tool_id_or_name:
                updated.append(agent_tool.model_copy(update={"id": existing.id}))
                found = True
            else:
                updated.append(existing)
        if not found:
            raise exceptions.NotFoundError(
                f"Agent tool {tool_id_or_name!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(agent_tools=updated)
        )

    async def delete_mcp_agent_tool(
        self, account: str, server_id: str, tool_id_or_name: str
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        remaining = [
            at
            for at in record.agent_tools
            if at.id != tool_id_or_name and at.tool_name != tool_id_or_name
        ]
        if len(remaining) == len(record.agent_tools):
            raise exceptions.NotFoundError(
                f"Agent tool {tool_id_or_name!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(agent_tools=remaining)
        )

    async def add_mcp_driver(
        self, account: str, server_id: str, driver: DriverConfig[Any]
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        existing_drivers: list[DriverConfig[Any]] = list(record.drivers)
        if any(d.identifier == driver.identifier for d in existing_drivers):
            raise exceptions.ConflictError(
                f"Driver {driver.identifier!r} already exists on MCP server {server_id!r}"
            )
        driver_with_id = driver.model_copy(
            update={"id": driver.id or str(uuid.uuid4())}
        )
        return await self.update_mcp_server(
            account,
            server_id,
            MCPServerUpdate(drivers=[*existing_drivers, driver_with_id]),
        )

    async def delete_mcp_driver(
        self, account: str, server_id: str, driver_id_or_identifier: str
    ) -> MCPServerRecord:
        record = await self.get_mcp_server(account, server_id, redact_drivers=False)
        existing_drivers: list[DriverConfig[Any]] = list(record.drivers)
        remaining = [
            d
            for d in existing_drivers
            if d.id != driver_id_or_identifier
            and d.identifier != driver_id_or_identifier
        ]
        if len(remaining) == len(existing_drivers):
            raise exceptions.DriverNotFoundError(
                f"Driver {driver_id_or_identifier!r} not found on MCP server {server_id!r}"
            )
        return await self.update_mcp_server(
            account, server_id, MCPServerUpdate(drivers=remaining)
        )

    async def upsert_a2a_skill(
        self, account: str, server_id: str, skill: A2AServerSkill
    ) -> A2AServerRecord:
        record = await self.get_a2a_server(account, server_id)
        updated: list[A2AServerSkill] = []
        replaced = False
        for existing in record.skills:
            if existing.id == skill.id:
                updated.append(skill)
                replaced = True
            else:
                updated.append(existing)
        if not replaced:
            updated.append(skill)
        return await self.update_a2a_server(
            account, server_id, A2AServerUpdate(skills=updated)
        )

    async def delete_a2a_skill(
        self, account: str, server_id: str, skill_id: str
    ) -> A2AServerRecord:
        record = await self.get_a2a_server(account, server_id)
        remaining = [s for s in record.skills if s.id != skill_id]
        if len(remaining) == len(record.skills):
            raise exceptions.NotFoundError(
                f"Skill {skill_id!r} not found on A2A server {server_id!r}"
            )
        clear_default = record.default_skill_id == skill_id
        return await self.update_a2a_server(
            account,
            server_id,
            A2AServerUpdate(
                skills=remaining,
                clear_default_skill_id=clear_default,
            ),
        )


# ---------------------------------------------------------------------------
# In-Memory Store (Standalone & Unit Tests)
# ---------------------------------------------------------------------------


class InMemoryServerStore(_BaseSubresourceMixin):
    def __init__(self, ensure_agent_exists: AgentExistsFn) -> None:
        self._ensure_agent_exists = ensure_agent_exists
        self._mcp: dict[tuple[str, str], MCPServerRecord] = {}
        self._a2a: dict[tuple[str, str], A2AServerRecord] = {}

    @staticmethod
    def _format_mcp(
        record: MCPServerRecord, *, redact_drivers: bool
    ) -> MCPServerRecord:
        cloned = copy.deepcopy(record)
        if redact_drivers:
            cloned.drivers = [_redact_driver(d) for d in cloned.drivers]
        return cloned

    async def list_mcp_servers(
        self, account: str, *, redact_drivers: bool = True
    ) -> list[MCPServerRecord]:
        items = [
            self._format_mcp(rec, redact_drivers=redact_drivers)
            for (acc, _), rec in self._mcp.items()
            if acc == account
        ]
        items.sort(key=lambda r: r.server_id)
        return items

    async def get_mcp_server(
        self, account: str, server_id: str, *, redact_drivers: bool = False
    ) -> MCPServerRecord:
        rec = self._mcp.get((account, server_id))
        if rec is None:
            raise exceptions.NotFoundError(f"MCP server {server_id!r} not found")
        return self._format_mcp(rec, redact_drivers=redact_drivers)

    async def create_mcp_server(
        self, account: str, payload: MCPServerCreate
    ) -> MCPServerRecord:
        server_id = payload.server_id or slugify_server_id(payload.name)
        key = (account, server_id)
        if key in self._mcp:
            raise exceptions.ConflictError(f"MCP server {server_id!r} already exists")
        await _validate_mcp_references(
            account, payload.toolkits, payload.agent_tools, self._ensure_agent_exists
        )
        now = _utc_now()
        prompts = [
            p.model_copy(update={"prompt_id": p.prompt_id or str(uuid.uuid4())})
            for p in payload.prompts
        ]
        drivers = [
            d.model_copy(update={"id": d.id or str(uuid.uuid4())})
            for d in payload.drivers
        ]
        record = MCPServerRecord(
            account=account,
            server_id=server_id,
            name=payload.name,
            description=payload.description,
            instructions=payload.instructions,
            version=payload.version,
            enabled=payload.enabled,
            parameters=copy.deepcopy(payload.parameters),
            prompts=prompts,
            toolkits=copy.deepcopy(payload.toolkits),
            agent_tools=copy.deepcopy(payload.agent_tools),
            drivers=drivers,
            created=now,
            modified=now,
        )
        self._mcp[key] = record
        return self._format_mcp(record, redact_drivers=True)

    async def update_mcp_server(
        self, account: str, server_id: str, payload: MCPServerUpdate
    ) -> MCPServerRecord:
        key = (account, server_id)
        existing = self._mcp.get(key)
        if existing is None:
            raise exceptions.NotFoundError(f"MCP server {server_id!r} not found")

        parameters = (
            copy.deepcopy(payload.parameters)
            if payload.parameters is not None
            else existing.parameters
        )
        prompts = (
            [
                p.model_copy(update={"prompt_id": p.prompt_id or str(uuid.uuid4())})
                for p in payload.prompts
            ]
            if payload.prompts is not None
            else existing.prompts
        )
        toolkits = (
            copy.deepcopy(payload.toolkits)
            if payload.toolkits is not None
            else existing.toolkits
        )
        agent_tools = (
            copy.deepcopy(payload.agent_tools)
            if payload.agent_tools is not None
            else existing.agent_tools
        )
        drivers: list[DriverConfig[Any]] = (
            [
                d.model_copy(update={"id": d.id or str(uuid.uuid4())})
                for d in payload.drivers
            ]
            if payload.drivers is not None
            else list(existing.drivers)
        )

        try:
            _validate_mcp_collections(
                prompts, toolkits, agent_tools, drivers, parameters
            )
        except ValueError as exc:
            raise exceptions.ConflictError(str(exc)) from exc

        await _validate_mcp_references(
            account, toolkits, agent_tools, self._ensure_agent_exists
        )

        updated = existing.model_copy(
            update={
                "name": payload.name if payload.name is not None else existing.name,
                "description": (
                    payload.description
                    if "description" in payload.model_fields_set
                    else existing.description
                ),
                "instructions": (
                    payload.instructions
                    if "instructions" in payload.model_fields_set
                    else existing.instructions
                ),
                "version": (
                    payload.version if payload.version is not None else existing.version
                ),
                "enabled": (
                    payload.enabled if payload.enabled is not None else existing.enabled
                ),
                "parameters": parameters,
                "prompts": prompts,
                "toolkits": toolkits,
                "agent_tools": agent_tools,
                "drivers": drivers,
                "modified": _utc_now(),
            }
        )
        self._mcp[key] = updated
        return self._format_mcp(updated, redact_drivers=True)

    async def delete_mcp_server(self, account: str, server_id: str) -> None:
        if self._mcp.pop((account, server_id), None) is None:
            raise exceptions.NotFoundError(f"MCP server {server_id!r} not found")

    # A2A
    async def list_a2a_servers(self, account: str) -> list[A2AServerRecord]:
        items = [
            copy.deepcopy(rec) for (acc, _), rec in self._a2a.items() if acc == account
        ]
        items.sort(key=lambda r: r.server_id)
        return items

    async def get_a2a_server(self, account: str, server_id: str) -> A2AServerRecord:
        rec = self._a2a.get((account, server_id))
        if rec is None:
            raise exceptions.NotFoundError(f"A2A server {server_id!r} not found")
        return copy.deepcopy(rec)

    async def create_a2a_server(
        self, account: str, payload: A2AServerCreate
    ) -> A2AServerRecord:
        server_id = payload.server_id or slugify_server_id(payload.name)
        key = (account, server_id)
        if key in self._a2a:
            raise exceptions.ConflictError(f"A2A server {server_id!r} already exists")
        await _validate_a2a_references(
            account, payload.skills, self._ensure_agent_exists
        )
        now = _utc_now()
        record = A2AServerRecord(
            account=account,
            server_id=server_id,
            name=payload.name,
            description=payload.description,
            version=payload.version,
            enabled=payload.enabled,
            provider_organization=payload.provider_organization,
            provider_url=payload.provider_url,
            default_input_modes=list(payload.default_input_modes),
            default_output_modes=list(payload.default_output_modes),
            default_skill_id=payload.default_skill_id,
            allowed_forwarded_headers=list(payload.allowed_forwarded_headers),
            skills=copy.deepcopy(payload.skills),
            created=now,
            modified=now,
        )
        self._a2a[key] = record
        return copy.deepcopy(record)

    async def update_a2a_server(
        self, account: str, server_id: str, payload: A2AServerUpdate
    ) -> A2AServerRecord:
        key = (account, server_id)
        existing = self._a2a.get(key)
        if existing is None:
            raise exceptions.NotFoundError(f"A2A server {server_id!r} not found")

        skills = (
            copy.deepcopy(payload.skills)
            if payload.skills is not None
            else existing.skills
        )
        if payload.clear_default_skill_id:
            default_skill_id = None
        elif "default_skill_id" in payload.model_fields_set:
            default_skill_id = payload.default_skill_id
        else:
            default_skill_id = existing.default_skill_id

        try:
            _validate_a2a_skills(skills, default_skill_id)
        except ValueError as exc:
            raise exceptions.ConflictError(str(exc)) from exc

        await _validate_a2a_references(account, skills, self._ensure_agent_exists)

        updated = existing.model_copy(
            update={
                "name": payload.name if payload.name is not None else existing.name,
                "description": (
                    payload.description
                    if payload.description is not None
                    else existing.description
                ),
                "version": (
                    payload.version if payload.version is not None else existing.version
                ),
                "enabled": (
                    payload.enabled if payload.enabled is not None else existing.enabled
                ),
                "provider_organization": (
                    payload.provider_organization
                    if payload.provider_organization is not None
                    else existing.provider_organization
                ),
                "provider_url": (
                    payload.provider_url
                    if payload.provider_url is not None
                    else existing.provider_url
                ),
                "default_input_modes": (
                    list(payload.default_input_modes)
                    if payload.default_input_modes is not None
                    else existing.default_input_modes
                ),
                "default_output_modes": (
                    list(payload.default_output_modes)
                    if payload.default_output_modes is not None
                    else existing.default_output_modes
                ),
                "default_skill_id": default_skill_id,
                "allowed_forwarded_headers": (
                    list(payload.allowed_forwarded_headers)
                    if payload.allowed_forwarded_headers is not None
                    else existing.allowed_forwarded_headers
                ),
                "skills": skills,
                "modified": _utc_now(),
            }
        )
        self._a2a[key] = updated
        return copy.deepcopy(updated)

    async def delete_a2a_server(self, account: str, server_id: str) -> None:
        if self._a2a.pop((account, server_id), None) is None:
            raise exceptions.NotFoundError(f"A2A server {server_id!r} not found")


# ---------------------------------------------------------------------------
# PostgreSQL Store
# ---------------------------------------------------------------------------


def _as_uuid_or_new(raw_id: str | None) -> uuid.UUID:
    if raw_id:
        try:
            return uuid.UUID(str(raw_id))
        except ValueError:
            pass
    return uuid.uuid4()


class PostgresServerStore(_BaseSubresourceMixin):
    def __init__(
        self,
        database: databases.Database,
        ensure_agent_exists: AgentExistsFn,
    ) -> None:
        self.database = database
        self._ensure_agent_exists = ensure_agent_exists

    async def _load_mcp_children(
        self, account: str, server_id: str, *, redact_drivers: bool
    ) -> tuple[
        list[MCPServerPrompt],
        list[MCPExposedToolkit],
        list[MCPAgentTool],
        list[Any],
    ]:
        prompt_rows = await self.database.fetch_all(
            mcp_server_prompts.select()
            .where(
                mcp_server_prompts.c.account == account,
                mcp_server_prompts.c.server_id == server_id,
            )
            .order_by(mcp_server_prompts.c.created.asc())
        )
        prompts: list[MCPServerPrompt] = []
        for row in prompt_rows:
            raw_args = _decode_json(row["arguments"], None)
            prompts.append(
                MCPServerPrompt(
                    prompt_id=str(row["id"]),
                    name=row["name"],
                    description=row["description"],
                    prompt=row["prompt"],
                    arguments=(
                        [PromptArgument.model_validate(a) for a in raw_args]
                        if raw_args is not None
                        else None
                    ),
                    icons=_decode_json(row["icons"], None),
                    meta=_decode_json(row["meta"], None),
                )
            )

        tk_rows = await self.database.fetch_all(
            mcp_server_toolkits.select()
            .where(
                mcp_server_toolkits.c.account == account,
                mcp_server_toolkits.c.server_id == server_id,
            )
            .order_by(mcp_server_toolkits.c.created.asc())
        )
        toolkits = [
            MCPExposedToolkit(
                id=str(row["id"]),
                toolkit=row["toolkit"],
                namespace=(
                    row["namespace"] if row["namespace"] != row["toolkit"] else None
                ),
                title=row["title"],
                source_agent_id=row["source_agent_id"],
                config=_decode_json(row["config"], {}),
                enabled_tools=_decode_json(row["enabled_tools"], None),
                disabled_tools=_decode_json(row["disabled_tools"], []),
            )
            for row in tk_rows
        ]

        at_rows = await self.database.fetch_all(
            mcp_server_agent_tools.select()
            .where(
                mcp_server_agent_tools.c.account == account,
                mcp_server_agent_tools.c.server_id == server_id,
            )
            .order_by(mcp_server_agent_tools.c.created.asc())
        )
        agent_tools: list[MCPAgentTool] = []
        for row in at_rows:
            raw_params = _decode_json(row["parameters"], None)
            agent_tools.append(
                MCPAgentTool(
                    id=str(row["id"]),
                    tool_name=row["tool_name"],
                    description=row["description"],
                    agent_id=row["agent_id"],
                    parameters=(
                        [MCPAgentToolParameter.model_validate(p) for p in raw_params]
                        if raw_params is not None
                        else None
                    ),
                    input_schema=_decode_json(row["input_schema"], None),
                    question_template=row["question_template"],
                    context_mapping=row["context_mapping"],
                    context_parameters=_decode_json(row["context_parameters"], []),
                    session_mode=row["session_mode"],
                    fixed_session_id=row["fixed_session_id"],
                )
            )

        drv_rows = await self.database.fetch_all(
            mcp_server_drivers.select()
            .where(
                mcp_server_drivers.c.account == account,
                mcp_server_drivers.c.server_id == server_id,
            )
            .order_by(mcp_server_drivers.c.created.asc())
        )
        drivers: list[Any] = []
        for row in drv_rows:
            try:
                cfg_cls = get_driver_config_klass(row["provider"])
            except Exception:
                logger.warning(
                    f"Skipping unregistered MCP server driver provider {row['provider']!r}"
                )
                continue
            drv = cfg_cls.model_validate(
                {
                    "id": str(row["id"]),
                    "name": row["driver"],
                    "identifier": row["identifier"],
                    "provider": row["provider"],
                    "config": _decode_json(row["config"], {}),
                }
            )
            decrypt_fields(drv.config)
            drivers.append(_redact_driver(drv) if redact_drivers else drv)

        return prompts, toolkits, agent_tools, drivers

    async def _replace_mcp_children(
        self,
        account: str,
        server_id: str,
        prompts: list[MCPServerPrompt],
        toolkits: list[MCPExposedToolkit],
        agent_tools: list[MCPAgentTool],
        drivers: list[DriverConfig[Any]],
    ) -> None:
        await self.database.execute(
            mcp_server_prompts.delete().where(
                mcp_server_prompts.c.account == account,
                mcp_server_prompts.c.server_id == server_id,
            )
        )
        for p in prompts:
            await self.database.execute(
                mcp_server_prompts.insert().values(
                    id=_as_uuid_or_new(p.prompt_id),
                    account=account,
                    server_id=server_id,
                    name=p.name,
                    description=p.description,
                    prompt=p.prompt,
                    arguments=(
                        [a.model_dump() for a in p.arguments]
                        if p.arguments is not None
                        else None
                    ),
                    icons=p.icons,
                    meta=p.meta,
                )
            )

        await self.database.execute(
            mcp_server_toolkits.delete().where(
                mcp_server_toolkits.c.account == account,
                mcp_server_toolkits.c.server_id == server_id,
            )
        )
        for tk in toolkits:
            await self.database.execute(
                mcp_server_toolkits.insert().values(
                    id=_as_uuid_or_new(tk.id),
                    account=account,
                    server_id=server_id,
                    namespace=tk.effective_namespace(),
                    toolkit=tk.toolkit,
                    title=tk.title,
                    source_agent_id=tk.source_agent_id,
                    config=tk.config,
                    enabled_tools=tk.enabled_tools,
                    disabled_tools=tk.disabled_tools,
                )
            )

        await self.database.execute(
            mcp_server_agent_tools.delete().where(
                mcp_server_agent_tools.c.account == account,
                mcp_server_agent_tools.c.server_id == server_id,
            )
        )
        for at in agent_tools:
            await self.database.execute(
                mcp_server_agent_tools.insert().values(
                    id=_as_uuid_or_new(at.id),
                    account=account,
                    server_id=server_id,
                    tool_name=at.tool_name,
                    description=at.description,
                    agent_id=at.agent_id,
                    parameters=(
                        [p.model_dump() for p in at.parameters]
                        if at.parameters is not None
                        else None
                    ),
                    input_schema=at.input_schema,
                    question_template=at.question_template,
                    context_mapping=at.context_mapping,
                    context_parameters=at.context_parameters,
                    session_mode=at.session_mode,
                    fixed_session_id=at.fixed_session_id,
                )
            )

        await self.database.execute(
            mcp_server_drivers.delete().where(
                mcp_server_drivers.c.account == account,
                mcp_server_drivers.c.server_id == server_id,
            )
        )
        for drv in drivers:
            await self.database.execute(
                mcp_server_drivers.insert().values(
                    id=_as_uuid_or_new(drv.id),
                    account=account,
                    server_id=server_id,
                    driver=drv.name,
                    provider=drv.provider,
                    identifier=drv.identifier,
                    config=encrypt_fields(drv.config),
                )
            )

    async def list_mcp_servers(
        self, account: str, *, redact_drivers: bool = True
    ) -> list[MCPServerRecord]:
        rows = await self.database.fetch_all(
            mcp_servers.select()
            .where(mcp_servers.c.account == account)
            .order_by(mcp_servers.c.server_id.asc())
        )
        result: list[MCPServerRecord] = []
        for row in rows:
            sid = row["server_id"]
            prompts, toolkits, agent_tools, drivers = await self._load_mcp_children(
                account, sid, redact_drivers=redact_drivers
            )
            result.append(
                MCPServerRecord(
                    account=account,
                    server_id=sid,
                    name=row["name"],
                    description=row["description"],
                    instructions=row["instructions"],
                    version=row["version"],
                    enabled=bool(row["enabled"]),
                    parameters=[
                        MCPServerParameter.model_validate(p)
                        for p in _decode_json(dict(row).get("parameters"), [])
                    ],
                    prompts=prompts,
                    toolkits=toolkits,
                    agent_tools=agent_tools,
                    drivers=drivers,
                    created=dict(row).get("created"),
                    modified=dict(row).get("modified"),
                )
            )
        return result

    async def get_mcp_server(
        self, account: str, server_id: str, *, redact_drivers: bool = False
    ) -> MCPServerRecord:
        row = await self.database.fetch_one(
            mcp_servers.select().where(
                mcp_servers.c.account == account,
                mcp_servers.c.server_id == server_id,
            )
        )
        if row is None:
            raise exceptions.NotFoundError(f"MCP server {server_id!r} not found")
        prompts, toolkits, agent_tools, drivers = await self._load_mcp_children(
            account, server_id, redact_drivers=redact_drivers
        )
        return MCPServerRecord(
            account=account,
            server_id=server_id,
            name=row["name"],
            description=row["description"],
            instructions=row["instructions"],
            version=row["version"],
            enabled=bool(row["enabled"]),
            parameters=[
                MCPServerParameter.model_validate(p)
                for p in _decode_json(dict(row).get("parameters"), [])
            ],
            prompts=prompts,
            toolkits=toolkits,
            agent_tools=agent_tools,
            drivers=drivers,
            created=dict(row).get("created"),
            modified=dict(row).get("modified"),
        )

    async def create_mcp_server(
        self, account: str, payload: MCPServerCreate
    ) -> MCPServerRecord:
        server_id = payload.server_id or slugify_server_id(payload.name)
        existing = await self.database.fetch_one(
            mcp_servers.select().where(
                mcp_servers.c.account == account,
                mcp_servers.c.server_id == server_id,
            )
        )
        if existing is not None:
            raise exceptions.ConflictError(f"MCP server {server_id!r} already exists")
        await _validate_mcp_references(
            account, payload.toolkits, payload.agent_tools, self._ensure_agent_exists
        )
        async with self.database.transaction():
            await self.database.execute(
                mcp_servers.insert().values(
                    account=account,
                    server_id=server_id,
                    name=payload.name,
                    description=payload.description,
                    instructions=payload.instructions,
                    version=payload.version,
                    enabled=payload.enabled,
                    parameters=[p.model_dump() for p in payload.parameters],
                )
            )
            await self._replace_mcp_children(
                account,
                server_id,
                payload.prompts,
                payload.toolkits,
                payload.agent_tools,
                payload.drivers,
            )
        return await self.get_mcp_server(account, server_id, redact_drivers=True)

    async def update_mcp_server(
        self, account: str, server_id: str, payload: MCPServerUpdate
    ) -> MCPServerRecord:
        existing = await self.get_mcp_server(account, server_id, redact_drivers=False)
        parameters = (
            payload.parameters
            if payload.parameters is not None
            else existing.parameters
        )
        prompts = payload.prompts if payload.prompts is not None else existing.prompts
        toolkits = (
            payload.toolkits if payload.toolkits is not None else existing.toolkits
        )
        agent_tools = (
            payload.agent_tools
            if payload.agent_tools is not None
            else existing.agent_tools
        )
        drivers: list[DriverConfig[Any]] = (
            list(payload.drivers)
            if payload.drivers is not None
            else list(existing.drivers)
        )

        try:
            _validate_mcp_collections(
                prompts, toolkits, agent_tools, drivers, parameters
            )
        except ValueError as exc:
            raise exceptions.ConflictError(str(exc)) from exc

        await _validate_mcp_references(
            account, toolkits, agent_tools, self._ensure_agent_exists
        )

        update_vals: dict[str, Any] = {
            "name": payload.name if payload.name is not None else existing.name,
            "description": (
                payload.description
                if "description" in payload.model_fields_set
                else existing.description
            ),
            "instructions": (
                payload.instructions
                if "instructions" in payload.model_fields_set
                else existing.instructions
            ),
            "version": (
                payload.version if payload.version is not None else existing.version
            ),
            "enabled": (
                payload.enabled if payload.enabled is not None else existing.enabled
            ),
            "parameters": [p.model_dump() for p in parameters],
        }
        async with self.database.transaction():
            await self.database.execute(
                mcp_servers.update()
                .where(
                    mcp_servers.c.account == account,
                    mcp_servers.c.server_id == server_id,
                )
                .values(**update_vals)
            )
            await self._replace_mcp_children(
                account, server_id, prompts, toolkits, agent_tools, drivers
            )
        return await self.get_mcp_server(account, server_id, redact_drivers=True)

    async def delete_mcp_server(self, account: str, server_id: str) -> None:
        await self.get_mcp_server(account, server_id, redact_drivers=True)
        await self.database.execute(
            mcp_servers.delete().where(
                mcp_servers.c.account == account,
                mcp_servers.c.server_id == server_id,
            )
        )

    # A2A PostgreSQL
    async def _load_a2a_skills(
        self, account: str, server_id: str
    ) -> list[A2AServerSkill]:
        rows = await self.database.fetch_all(
            a2a_server_skills.select()
            .where(
                a2a_server_skills.c.account == account,
                a2a_server_skills.c.server_id == server_id,
            )
            .order_by(a2a_server_skills.c.created.asc())
        )
        return [
            A2AServerSkill(
                id=row["skill_id"],
                agent_id=row["agent_id"],
                name=row["name"],
                description=row["description"],
                tags=_decode_json(row["tags"], []),
                examples=_decode_json(row["examples"], []),
                input_modes=_decode_json(row["input_modes"], ["text/plain"]),
                output_modes=_decode_json(row["output_modes"], ["text/plain"]),
                default_arguments=_decode_json(row["default_arguments"], {}),
                enabled=bool(row["enabled"]),
            )
            for row in rows
        ]

    async def _replace_a2a_skills(
        self, account: str, server_id: str, skills: list[A2AServerSkill]
    ) -> None:
        await self.database.execute(
            a2a_server_skills.delete().where(
                a2a_server_skills.c.account == account,
                a2a_server_skills.c.server_id == server_id,
            )
        )
        for skill in skills:
            await self.database.execute(
                a2a_server_skills.insert().values(
                    account=account,
                    server_id=server_id,
                    skill_id=skill.id,
                    agent_id=skill.agent_id,
                    name=skill.name,
                    description=skill.description,
                    tags=skill.tags,
                    examples=skill.examples,
                    input_modes=skill.input_modes,
                    output_modes=skill.output_modes,
                    default_arguments=skill.default_arguments,
                    enabled=skill.enabled,
                )
            )

    async def list_a2a_servers(self, account: str) -> list[A2AServerRecord]:
        rows = await self.database.fetch_all(
            a2a_servers.select()
            .where(a2a_servers.c.account == account)
            .order_by(a2a_servers.c.server_id.asc())
        )
        result: list[A2AServerRecord] = []
        for row in rows:
            sid = row["server_id"]
            skills = await self._load_a2a_skills(account, sid)
            result.append(
                A2AServerRecord(
                    account=account,
                    server_id=sid,
                    name=row["name"],
                    description=row["description"],
                    version=row["version"],
                    enabled=bool(row["enabled"]),
                    provider_organization=row["provider_organization"],
                    provider_url=row["provider_url"],
                    default_input_modes=_decode_json(
                        row["default_input_modes"], ["text/plain"]
                    ),
                    default_output_modes=_decode_json(
                        row["default_output_modes"], ["text/plain"]
                    ),
                    default_skill_id=row["default_skill_id"],
                    allowed_forwarded_headers=_decode_json(
                        row["allowed_forwarded_headers"], []
                    ),
                    skills=skills,
                    created=dict(row).get("created"),
                    modified=dict(row).get("modified"),
                )
            )
        return result

    async def get_a2a_server(self, account: str, server_id: str) -> A2AServerRecord:
        row = await self.database.fetch_one(
            a2a_servers.select().where(
                a2a_servers.c.account == account,
                a2a_servers.c.server_id == server_id,
            )
        )
        if row is None:
            raise exceptions.NotFoundError(f"A2A server {server_id!r} not found")
        skills = await self._load_a2a_skills(account, server_id)
        return A2AServerRecord(
            account=account,
            server_id=server_id,
            name=row["name"],
            description=row["description"],
            version=row["version"],
            enabled=bool(row["enabled"]),
            provider_organization=row["provider_organization"],
            provider_url=row["provider_url"],
            default_input_modes=_decode_json(
                row["default_input_modes"], ["text/plain"]
            ),
            default_output_modes=_decode_json(
                row["default_output_modes"], ["text/plain"]
            ),
            default_skill_id=row["default_skill_id"],
            allowed_forwarded_headers=_decode_json(
                row["allowed_forwarded_headers"], []
            ),
            skills=skills,
            created=dict(row).get("created"),
            modified=dict(row).get("modified"),
        )

    async def create_a2a_server(
        self, account: str, payload: A2AServerCreate
    ) -> A2AServerRecord:
        server_id = payload.server_id or slugify_server_id(payload.name)
        existing = await self.database.fetch_one(
            a2a_servers.select().where(
                a2a_servers.c.account == account,
                a2a_servers.c.server_id == server_id,
            )
        )
        if existing is not None:
            raise exceptions.ConflictError(f"A2A server {server_id!r} already exists")
        await _validate_a2a_references(
            account, payload.skills, self._ensure_agent_exists
        )
        async with self.database.transaction():
            await self.database.execute(
                a2a_servers.insert().values(
                    account=account,
                    server_id=server_id,
                    name=payload.name,
                    description=payload.description,
                    version=payload.version,
                    enabled=payload.enabled,
                    provider_organization=payload.provider_organization,
                    provider_url=payload.provider_url,
                    default_input_modes=payload.default_input_modes,
                    default_output_modes=payload.default_output_modes,
                    default_skill_id=payload.default_skill_id,
                    allowed_forwarded_headers=payload.allowed_forwarded_headers,
                )
            )
            await self._replace_a2a_skills(account, server_id, payload.skills)
        return await self.get_a2a_server(account, server_id)

    async def update_a2a_server(
        self, account: str, server_id: str, payload: A2AServerUpdate
    ) -> A2AServerRecord:
        existing = await self.get_a2a_server(account, server_id)
        skills = payload.skills if payload.skills is not None else existing.skills
        if payload.clear_default_skill_id:
            default_skill_id = None
        elif "default_skill_id" in payload.model_fields_set:
            default_skill_id = payload.default_skill_id
        else:
            default_skill_id = existing.default_skill_id

        try:
            _validate_a2a_skills(skills, default_skill_id)
        except ValueError as exc:
            raise exceptions.ConflictError(str(exc)) from exc

        await _validate_a2a_references(account, skills, self._ensure_agent_exists)

        update_vals: dict[str, Any] = {
            "name": payload.name if payload.name is not None else existing.name,
            "description": (
                payload.description
                if payload.description is not None
                else existing.description
            ),
            "version": (
                payload.version if payload.version is not None else existing.version
            ),
            "enabled": (
                payload.enabled if payload.enabled is not None else existing.enabled
            ),
            "provider_organization": (
                payload.provider_organization
                if payload.provider_organization is not None
                else existing.provider_organization
            ),
            "provider_url": (
                payload.provider_url
                if payload.provider_url is not None
                else existing.provider_url
            ),
            "default_input_modes": (
                payload.default_input_modes
                if payload.default_input_modes is not None
                else existing.default_input_modes
            ),
            "default_output_modes": (
                payload.default_output_modes
                if payload.default_output_modes is not None
                else existing.default_output_modes
            ),
            "default_skill_id": default_skill_id,
            "allowed_forwarded_headers": (
                payload.allowed_forwarded_headers
                if payload.allowed_forwarded_headers is not None
                else existing.allowed_forwarded_headers
            ),
        }
        async with self.database.transaction():
            await self.database.execute(
                a2a_servers.update()
                .where(
                    a2a_servers.c.account == account,
                    a2a_servers.c.server_id == server_id,
                )
                .values(**update_vals)
            )
            await self._replace_a2a_skills(account, server_id, skills)
        return await self.get_a2a_server(account, server_id)

    async def delete_a2a_server(self, account: str, server_id: str) -> None:
        await self.get_a2a_server(account, server_id)
        await self.database.execute(
            a2a_servers.delete().where(
                a2a_servers.c.account == account,
                a2a_servers.c.server_id == server_id,
            )
        )
