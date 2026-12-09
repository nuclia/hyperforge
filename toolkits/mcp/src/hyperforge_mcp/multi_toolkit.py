from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

import mcp.types as types
from hyperforge import PROMPT_ENVIRONMENT
from hyperforge.configure import toolkit
from hyperforge.harness_sdk import (
    BaseToolkit,
    HarnessEventType,
    HarnessSkill,
    HarnessTool,
    ToolCallContext,
    ToolkitConfig,
    ToolkitRuntime,
)
from hyperforge.llm import NoopNuaClient
from hyperforge.llm_config import LLMConfig, LLMField, llm_defaults
from hyperforge.manager import Manager
from pydantic import BaseModel, Field, model_validator

from .toolkit import MCPToolkit, MCPToolkitConfig, _safe_identifier
from .tools import SYSTEM_SUMMARIZE_TOOLS

logger = logging.getLogger("hyperforge.mcp.multi")

_TOOLS_SUMMARY_PROMPT = PROMPT_ENVIRONMENT.from_string(
    """Summarize the capabilities of the following MCP server tools concisely (2-4 sentences) so a router agent can decide when to select this MCP server:

Server: {{ server_title }} (`{{ server_id }}`)
{% for item in tools -%}
- `{{ item.name }}`: {{ item.description or item.name }}
{% endfor -%}
"""
)

_PROMPTS_SUMMARY_PROMPT = PROMPT_ENVIRONMENT.from_string(
    """Summarize the domain workflows/prompts offered by this MCP server concisely (1-3 sentences):

Server: {{ server_title }} (`{{ server_id }}`)
{% for item in prompts -%}
- `{{ item.name }}`: {{ item.description or item.name }}
{% endfor -%}
"""
)


class MCPServerSummary(BaseModel):
    """Compact summary of a single MCP server's tools, prompts, and resources."""

    server_id: str
    source: str
    title: str
    server_instructions: str = ""
    tools_summary: str
    prompts_summary: str
    tool_names: list[str] = Field(default_factory=list)
    prompt_names: list[str] = Field(default_factory=list)
    resource_uris: list[str] = Field(default_factory=list)


class SelectMCPServerInput(BaseModel):
    server_id: str = Field(
        description="Identifier of the MCP server to select and load tools from."
    )


class ActivatedMCPToolInfo(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class MCPPromptInfo(BaseModel):
    name: str
    description: str = ""
    instructions: str = ""
    arguments: list[dict[str, Any]] = Field(default_factory=list)


class SelectMCPServerOutput(BaseModel):
    server_id: str
    title: str
    server_instructions: str = ""
    tools_summary: str
    prompts_summary: str
    activated_tools: list[ActivatedMCPToolInfo] = Field(default_factory=list)
    prompts: list[MCPPromptInfo] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)
    next_step: str


class MultiMCPToolkitConfig(ToolkitConfig):
    """Configuration for two-stage Multi-MCP server selection and deep tool loading."""

    toolkit: Literal["multi_mcp"] = "multi_mcp"
    servers: list[MCPToolkitConfig] = Field(
        default_factory=list,
        title="MCP server configurations",
        description="List of MCP servers whose tools and prompts are summarized for routing.",
    )
    summarize_model: LLMField = Field(
        default=LLMConfig(model_id=llm_defaults.default),
        title="Summarize model",
        description="Model used to summarize each MCP server's available tools and prompts.",
    )
    use_llm_summary: bool = Field(
        default=True,
        title="Use LLM summarization",
        description=(
            "Summarize each server's tools and prompts with `summarize_model` during preload "
            "(falls back to deterministic catalog summaries when disabled or offline)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_configs(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "servers" not in data and "configs" in data:
            raw_configs = data.pop("configs")
            normalized: list[Any] = []
            for item in raw_configs or []:
                if isinstance(item, Mapping):
                    entry = dict(item)
                    entry.pop("module", None)
                    entry.setdefault("toolkit", "mcp")
                    normalized.append(entry)
                else:
                    normalized.append(item)
            data["servers"] = normalized
        return data


def _deterministic_tools_summary(tools: Sequence[types.Tool]) -> str:
    if not tools:
        return "No tools available."
    parts = [
        f"{t.name} ({(t.description or '').strip() or 'no description'})"
        for t in tools[:15]
    ]
    suffix = f" (+{len(tools) - 15} more)" if len(tools) > 15 else ""
    return "Tools: " + "; ".join(parts) + suffix


def _deterministic_prompts_summary(prompts: Sequence[types.Prompt]) -> str:
    if not prompts:
        return "No prompts available."
    parts = [
        f"{p.name} ({(p.description or '').strip() or 'workflow prompt'})"
        for p in prompts[:10]
    ]
    suffix = f" (+{len(prompts) - 10} more)" if len(prompts) > 10 else ""
    return "Prompts: " + "; ".join(parts) + suffix


@toolkit(
    id="multi_mcp",
    title="Multi-MCP Summarized Router Toolkit",
    description=(
        "Summarize tools and prompts across multiple MCP servers so AgentHarness "
        "first selects the appropriate MCP server and then loads its tools for deep interaction."
    ),
    config_schema=MultiMCPToolkitConfig,
)
class MultiMCPToolkit(BaseToolkit[MultiMCPToolkitConfig]):
    """Two-stage Multi-MCP toolkit.

    1. **Summarization & Server Choice**: `preload()` connects to each configured
       MCP server, summarizes its tools and prompts, and exposes a single eager
       `select_mcp_server` router tool whose description lists all server summaries.
    2. **Deep Interaction**: Calling `select_mcp_server(server_id=...)` activates
       that server's lazy tools on `AgentHarness` and returns their full schemas and
       prompt instructions so the harness can chain multi-step tool calls via `call_tool`.
    """

    toolkit_id = "multi_mcp"

    def __init__(
        self, config: MultiMCPToolkitConfig, *, namespace: str | None = None
    ) -> None:
        super().__init__(config, namespace=namespace)
        self._children: dict[str, MCPToolkit] = {}
        self._child_raw_tool_names: dict[str, list[str]] = {}
        self.server_summaries: list[MCPServerSummary] = []
        self._preload_nuclia_tokens: tuple[float, float] = (0.0, 0.0)
        self._preload_usage_reported: bool = False
        self._preloaded: bool = False

    def _allocate_server_ids(self) -> list[tuple[str, MCPToolkitConfig]]:
        used: set[str] = set()
        allocated: list[tuple[str, MCPToolkitConfig]] = []
        for srv_cfg in self.config.servers:
            base = _safe_identifier(srv_cfg.namespace or srv_cfg.id or srv_cfg.source)
            if len(base) > 32:
                base = _safe_identifier(srv_cfg.namespace or srv_cfg.source)
            candidate = base
            idx = 2
            while candidate in used:
                candidate = f"{base}_{idx}"
                idx += 1
            used.add(candidate)
            allocated.append((candidate, srv_cfg))
        return allocated

    async def _summarize_server(
        self,
        server_id: str,
        child: MCPToolkit,
        manager: Manager | None,
    ) -> tuple[MCPServerSummary, float, float]:
        title = child.config.title or child.config.source
        in_tok_total = 0.0
        out_tok_total = 0.0

        tools_summary = _deterministic_tools_summary(child.tools)
        prompts_summary = _deterministic_prompts_summary(child.prompts)

        if (
            self.config.use_llm_summary
            and manager is not None
            and hasattr(manager, "nua")
            and manager.nua is not None
            and not isinstance(manager.nua, NoopNuaClient)
        ):
            if child.tools:
                try:
                    t_text, in_t, out_t, _ = await manager.execute(
                        prompt=_TOOLS_SUMMARY_PROMPT.render(
                            server_id=server_id,
                            server_title=title,
                            tools=child.tools,
                        ),
                        system=SYSTEM_SUMMARIZE_TOOLS,
                        user_id="multi_mcp_summarize_tools",
                        model=self.config.summarize_model,
                        max_tokens=512,
                    )
                    if t_text.strip():
                        tools_summary = t_text.strip()
                    in_tok_total += in_t
                    out_tok_total += out_t
                except Exception as exc:
                    logger.warning(
                        "MultiMCPToolkit fallback to deterministic tool summary for %r: %s",
                        server_id,
                        exc,
                    )
            if child.prompts:
                try:
                    p_text, in_p, out_p, _ = await manager.execute(
                        prompt=_PROMPTS_SUMMARY_PROMPT.render(
                            server_id=server_id,
                            server_title=title,
                            prompts=child.prompts,
                        ),
                        user_id="multi_mcp_summarize_prompts",
                        model=self.config.summarize_model,
                        max_tokens=384,
                    )
                    if p_text.strip():
                        prompts_summary = p_text.strip()
                    in_tok_total += in_p
                    out_tok_total += out_p
                except Exception as exc:
                    logger.warning(
                        "MultiMCPToolkit fallback to deterministic prompt summary for %r: %s",
                        server_id,
                        exc,
                    )

        raw_tools = await child.build_tools()
        scoped_names = [f"{server_id}_{t.name}" for t in raw_tools]
        return (
            MCPServerSummary(
                server_id=server_id,
                source=child.config.source,
                title=title,
                server_instructions=child.server_instructions.strip(),
                tools_summary=tools_summary,
                prompts_summary=prompts_summary,
                tool_names=scoped_names,
                prompt_names=[p.name for p in child.prompts],
                resource_uris=[str(r.uri) for r in child.resources],
            ),
            in_tok_total,
            out_tok_total,
        )

    async def preload(self, runtime: ToolkitRuntime) -> None:
        if self._preloaded:
            return
        allocated = self._allocate_server_ids()
        children: list[tuple[str, MCPToolkit]] = []
        for server_id, srv_cfg in allocated:
            child_cfg = srv_cfg.model_copy(
                update={"namespace": server_id, "lazy_load": True}
            )
            child = MCPToolkit(child_cfg, namespace=server_id)
            children.append((server_id, child))

        await asyncio.gather(*(child.preload(runtime) for _, child in children))

        manager: Manager | None = None
        ctx_mgr = runtime.execution_context.get("manager")
        if isinstance(ctx_mgr, Manager):
            manager = ctx_mgr
        elif runtime.nua_client is not None:
            manager = Manager()
            manager.nua = runtime.nua_client
            manager.drivers.update(runtime.drivers)

        summarized = [
            await self._summarize_server(server_id, child, manager)
            for server_id, child in children
        ]

        total_in = 0.0
        total_out = 0.0
        self._children.clear()
        self._child_raw_tool_names.clear()
        self.server_summaries.clear()
        for (server_id, child), (summary, in_t, out_t) in zip(
            children, summarized, strict=True
        ):
            self._children[server_id] = child
            self._child_raw_tool_names[server_id] = list(summary.tool_names)
            self.server_summaries.append(summary)
            total_in += in_t
            total_out += out_t

        self._preload_nuclia_tokens = (total_in, total_out)
        self._preloaded = True

    def _router_description(self) -> str:
        if not self.server_summaries:
            return (
                "Select an MCP server by `server_id` to load and activate its tools "
                "and prompts for deep multi-step interaction."
            )
        lines = [
            "Select an MCP server to load and activate its full toolset and prompts for deep interaction.",
            "Available MCP servers (summarized):",
        ]
        for s in self.server_summaries:
            lines.append(
                f"- `{s.server_id}` ({s.title}): {s.tools_summary} | {s.prompts_summary}"
            )
        return "\n".join(lines)

    def _qualified_tool_names(self, server_id: str) -> list[str]:
        prefix = f"{self.namespace}__" if self.namespace else ""
        return [
            name if name.startswith(prefix) else f"{prefix}{name}"
            for name in self._child_raw_tool_names.get(server_id, [])
        ]

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        server_ids = [s.server_id for s in self.server_summaries]
        select_schema = SelectMCPServerInput.model_json_schema()
        if server_ids:
            select_schema["properties"]["server_id"]["enum"] = server_ids

        async def _select_mcp_server(
            call_context: ToolCallContext, value: SelectMCPServerInput
        ) -> SelectMCPServerOutput:
            if not self._preload_usage_reported and (
                self._preload_nuclia_tokens[0] > 0.0
                or self._preload_nuclia_tokens[1] > 0.0
            ):
                self._preload_usage_reported = True
                call_context.record_usage(
                    nuclia_input_tokens=self._preload_nuclia_tokens[0],
                    nuclia_output_tokens=self._preload_nuclia_tokens[1],
                )

            summary = next(
                (s for s in self.server_summaries if s.server_id == value.server_id),
                None,
            )
            child = self._children.get(value.server_id)
            if summary is None or child is None:
                valid = ", ".join(server_ids) or "none"
                raise ValueError(
                    f"Unknown MCP server_id {value.server_id!r}. Valid server_ids: {valid}"
                )

            target_names = self._qualified_tool_names(value.server_id)
            load_fn = getattr(call_context.harness, "load_tools", None)
            activate_fn = getattr(call_context.harness, "activate_tools", None)
            activated: list[HarnessTool[Any, Any]] = []
            if callable(load_fn) and target_names:
                activated = await load_fn(target_names)
            elif callable(activate_fn) and target_names:
                activated = await activate_fn(target_names)

            emit_fn = getattr(call_context.harness, "emit", None)
            if callable(emit_fn):
                step_res = call_context.emit(
                    HarnessEventType.WORKFLOW_STEP,
                    {
                        "module": "multi_mcp",
                        "title": f"Multi-MCP: Selected server {value.server_id}",
                        "agent_path": f"/context/multi_mcp/{value.server_id}",
                        "value": ", ".join(t.name for t in activated),
                        "reason": summary.tools_summary,
                    },
                )
                if inspect.isawaitable(step_res):
                    await step_res

            prompt_infos = [
                MCPPromptInfo(
                    name=p.name,
                    description=p.description or "",
                    instructions=child.prompt_bodies.get(p.name, ""),
                    arguments=[
                        {
                            "name": a.name,
                            "required": bool(a.required),
                            "description": a.description or "",
                        }
                        for a in (p.arguments or [])
                    ],
                )
                for p in child.prompts
            ]

            return SelectMCPServerOutput(
                server_id=summary.server_id,
                title=summary.title,
                server_instructions=summary.server_instructions,
                tools_summary=summary.tools_summary,
                prompts_summary=summary.prompts_summary,
                activated_tools=[
                    ActivatedMCPToolInfo(
                        name=t.name,
                        description=t.description,
                        parameters=t.parameters,
                    )
                    for t in activated
                ],
                prompts=prompt_infos,
                resources=list(summary.resource_uris),
                next_step=(
                    "Tools for this MCP server are now loaded into your active toolset. "
                    "Call the loaded tools directly (e.g. "
                    + ", ".join(f"`{t.name}`" for t in activated[:5])
                    + ") across as many turns as needed to complete the task, or call "
                    "`select_mcp_server` again if you also need another MCP server."
                ),
            )

        select_tool = HarnessTool(
            name="select_mcp_server",
            description=self._router_description(),
            handler=_select_mcp_server,
            parameters_schema=select_schema,
            lazy_load=False,
        )

        lazy_server_tools: list[HarnessTool[Any, Any]] = []
        for server_id, child in self._children.items():
            for raw_tool in await child.build_tools():
                scoped_name = (
                    raw_tool.name
                    if raw_tool.name.startswith(f"{server_id}_")
                    else f"{server_id}_{raw_tool.name}"
                )
                lazy_server_tools.append(
                    replace(raw_tool, name=scoped_name, lazy_load=True)
                )

        return [select_tool, *lazy_server_tools]

    async def build_skills(self) -> Sequence[HarnessSkill]:
        catalog_bullets = [
            f"- `{s.server_id}` (**{s.title}**)\n  - {s.tools_summary}\n  - {s.prompts_summary}"
            for s in self.server_summaries
        ]
        catalog_block = (
            "\n".join(catalog_bullets)
            if catalog_bullets
            else "- (MCP servers will be summarized upon preload.)"
        )
        router_skill = HarnessSkill(
            id="multi_mcp_router_guide",
            name="Multi-MCP Two-Stage Server Selection & Deep Interaction",
            description=(
                "Workflow for choosing among summarized MCP servers first and then "
                "executing deep multi-step interactions with the selected server's tools."
            ),
            instructions=(
                "Follow this two-stage workflow whenever answering questions with Multi-MCP:\n"
                "1. **Choose MCP Server**: Review the summarized servers below and call "
                "`{namespace_prefix}select_mcp_server(server_id=...)` for the server whose "
                "tools/prompts match the task.\n"
                "2. **Deep Interaction**: Once `{namespace_prefix}select_mcp_server` loads "
                "the chosen server's tools, call those loaded tools directly across one or "
                "more turns until the task is completely resolved. You may select an "
                "additional MCP server if a task spans multiple domains.\n\n"
                f"Summarized MCP Servers:\n{catalog_block}"
            ),
            recommended_tools=("select_mcp_server",),
            preload=bool(self.server_summaries),
        )

        skills: list[HarnessSkill] = [router_skill]
        for summary in self.server_summaries:
            child = self._children.get(summary.server_id)
            prompt_details = ""
            if child is not None and child.prompt_bodies:
                rendered_prompts = "\n\n".join(
                    f"Prompt `{p_name}`:\n{p_body}"
                    for p_name, p_body in child.prompt_bodies.items()
                )
                prompt_details = f"\n\nServer Prompt Playbooks:\n{rendered_prompts}"
            skills.append(
                HarnessSkill(
                    id=f"server_{summary.server_id}",
                    name=f"MCP Server: {summary.title} ({summary.server_id})",
                    description=f"{summary.tools_summary} {summary.prompts_summary}".strip(),
                    instructions=(
                        f"MCP server `{summary.server_id}` (**{summary.title}**).\n\n"
                        f"{summary.tools_summary}\n\n{summary.prompts_summary}"
                        f"{prompt_details}\n\n"
                        "Execute activated tools via `call_tool(tool_name=..., arguments=...)`."
                    ),
                    recommended_tools=tuple(summary.tool_names),
                    preload=False,
                )
            )
        return skills


__all__ = [
    "ActivatedMCPToolInfo",
    "MCPPromptInfo",
    "MCPServerSummary",
    "MultiMCPToolkit",
    "MultiMCPToolkitConfig",
    "SelectMCPServerInput",
    "SelectMCPServerOutput",
]
