"""In-memory persistence store and protocol for MCP Servers and A2A Servers."""

from __future__ import annotations

import copy
import datetime
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from hyperforge import exceptions
from hyperforge.driver import DriverConfig
from hyperforge.encryption import dump_without_encrypted_fields
from hyperforge.servers.models import (
    A2AServerCreate,
    A2AServerRecord,
    A2AServerSkill,
    A2AServerUpdate,
    MCPAgentTool,
    MCPExposedToolkit,
    MCPServerCreate,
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
