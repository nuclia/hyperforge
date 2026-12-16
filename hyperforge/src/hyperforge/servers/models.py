"""Pydantic domain models for first-class MCP Servers and A2A Servers."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from hyperforge import PROMPT_ENVIRONMENT
from hyperforge.agent_configurations import default_configuration_parameters
from hyperforge.configure import get_toolkit_config_instance, validate_driver
from hyperforge.driver import DriverConfig
from hyperforge.harness_sdk.toolkits import ToolkitConfig, _validate_namespace
from hyperforge.prompts import PromptConfig

_SERVER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,128}$")


def validate_server_id(value: str) -> str:
    cleaned = value.strip()
    if not _SERVER_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid server_id {value!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,127}}$"
        )
    return cleaned


def slugify_server_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not slug or not slug[0].isalnum():
        return f"srv-{uuid.uuid4().hex[:12]}"
    return slug[:128]


def _serialize_context_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


ValidatedDriverConfig = Annotated[DriverConfig[Any], BeforeValidator(validate_driver)]


# ---------------------------------------------------------------------------
# MCP Server Models
# ---------------------------------------------------------------------------


class MCPServerPrompt(PromptConfig):
    """Prompt template with arguments exposed on an MCP Server."""


class MCPServerParameter(BaseModel):
    """Server-level parameter defined on an MCP Server and injected into tool/agent context."""

    name: str = Field(min_length=1)
    value: str = ""
    description: str | None = None
    inject_in_context: bool = True

    @field_validator("name")
    @classmethod
    def check_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MCPServerParameter name must not be blank")
        return cleaned


class MCPExposedToolkit(BaseModel):
    """Configures a registered Hyperforge toolkit and filters which tools are exposed."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    toolkit: str = Field(
        min_length=1,
        description="Registered toolkit provider ID (e.g. 'nucliadb', 'http', 'perplexity').",
    )
    namespace: str | None = Field(
        default=None,
        description="Optional namespace prefix applied to exposed tools (e.g. 'docs' -> 'docs__ask').",
    )
    title: str | None = None
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Toolkit-specific configuration payload.",
    )
    source_agent_id: str | None = Field(
        default=None,
        description="Optional agent ID in the same account whose configured drivers can satisfy this toolkit.",
    )
    enabled_tools: list[str] | None = Field(
        default=None,
        description="Allowlist of tool names (raw or namespaced). None exposes all tools in the toolkit.",
    )
    disabled_tools: list[str] = Field(
        default_factory=list,
        description="Denylist of tool names (raw or namespaced) excluded from exposure.",
    )

    @field_validator("namespace")
    @classmethod
    def check_namespace(cls, value: str | None) -> str | None:
        return _validate_namespace(value)

    def effective_namespace(self) -> str:
        return self.namespace or self.toolkit

    def to_toolkit_config(self) -> ToolkitConfig:
        payload: dict[str, Any] = {
            **self.config,
            "id": self.id,
            "toolkit": self.toolkit,
            "namespace": self.namespace,
            "title": self.title,
        }
        return get_toolkit_config_instance(payload)

    def is_tool_enabled(self, raw_name: str, exposed_name: str) -> bool:
        candidates = {raw_name, exposed_name}
        if self.disabled_tools and candidates.intersection(self.disabled_tools):
            return False
        if self.enabled_tools is not None:
            return bool(candidates.intersection(self.enabled_tools))
        return True


class MCPAgentToolParameter(BaseModel):
    """Declarative parameter definition for a wrapped Agent MCP tool."""

    name: str = Field(min_length=1)
    type: Literal["string", "number", "integer", "boolean", "array", "object"] = (
        "string"
    )
    description: str | None = None
    required: bool = True
    default: Any = None
    enum: list[Any] | None = None
    items: dict[str, Any] | None = None
    properties: dict[str, Any] | None = None

    def to_json_schema_property(self) -> dict[str, Any]:
        prop: dict[str, Any] = {"type": self.type}
        if self.description:
            prop["description"] = self.description
        if self.default is not None:
            prop["default"] = self.default
        if self.enum is not None:
            prop["enum"] = list(self.enum)
        if self.type == "array":
            prop["items"] = self.items or {"type": "string"}
        if self.type == "object" and self.properties is not None:
            prop["properties"] = dict(self.properties)
        return prop


class MCPAgentTool(BaseModel):
    """Wraps an existing Hyperforge agent as an MCP tool with context-loop parameter mapping."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tool_name: str = Field(min_length=1)
    description: str = Field(default="")
    agent_id: str = Field(min_length=1)
    parameters: list[MCPAgentToolParameter] | None = Field(
        default=None,
        description="Structured parameter definitions compiled to input_schema and injected into agent context.",
    )
    input_schema: dict[str, Any] | None = Field(
        default=None,
        description="Explicit JSON Schema (type='object'). Overrides `parameters` schema generation when set.",
    )
    question_template: str | None = Field(
        default=None,
        description="Optional Jinja2 or {var} template rendered with tool arguments to form the agent question.",
    )
    context_mapping: Literal["all", "selected"] = Field(
        default="all",
        description="Whether all tool arguments or only `context_parameters` are forwarded into the agent context loop.",
    )
    context_parameters: list[str] = Field(
        default_factory=list,
        description="Parameter names forwarded into the agent context loop when context_mapping == 'selected'.",
    )
    session_mode: Literal["mcp_session", "ephemeral", "fixed"] = Field(
        default="mcp_session",
        description="How MCP tool invocations map to Hyperforge agent conversation sessions.",
    )
    fixed_session_id: str | None = None

    @field_validator("tool_name")
    @classmethod
    def check_tool_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not _TOOL_NAME_RE.fullmatch(cleaned):
            raise ValueError(
                f"Invalid tool_name {value!r}: must match ^[a-zA-Z0-9_.-]{{1,128}}$"
            )
        return cleaned

    @field_validator("input_schema")
    @classmethod
    def check_input_schema(cls, schema: dict[str, Any] | None) -> dict[str, Any] | None:
        if schema is not None and schema.get("type") != "object":
            raise ValueError("MCPAgentTool input_schema must have type 'object'")
        return schema

    @model_validator(mode="after")
    def validate_parameter_consistency(self) -> "MCPAgentTool":
        if self.parameters:
            seen: set[str] = set()
            for param in self.parameters:
                if param.name in seen:
                    raise ValueError(
                        f"Duplicate parameter name {param.name!r} on tool {self.tool_name!r}"
                    )
                seen.add(param.name)
        if self.session_mode == "fixed" and (
            not self.fixed_session_id or not self.fixed_session_id.strip()
        ):
            raise ValueError(
                "fixed_session_id is required when session_mode == 'fixed'"
            )
        return self

    def resolved_input_schema(self) -> dict[str, Any]:
        if self.input_schema is not None:
            return dict(self.input_schema)
        if self.parameters is not None:
            properties = {
                param.name: param.to_json_schema_property() for param in self.parameters
            }
            required = [param.name for param in self.parameters if param.required]
            schema: dict[str, Any] = {
                "type": "object",
                "properties": properties,
            }
            if required:
                schema["required"] = required
            return schema
        return {
            "type": "object",
            "properties": default_configuration_parameters(),
            "required": ["query"],
        }

    def apply_defaults(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(arguments)
        if self.parameters:
            for param in self.parameters:
                if param.name not in merged and param.default is not None:
                    merged[param.name] = param.default
        schema = self.resolved_input_schema()
        props = schema.get("properties")
        if isinstance(props, dict):
            for prop_name, prop_schema in props.items():
                if (
                    prop_name not in merged
                    and isinstance(prop_schema, dict)
                    and "default" in prop_schema
                ):
                    merged[prop_name] = prop_schema["default"]
        return merged

    def extract_context_arguments(self, arguments: Mapping[str, Any]) -> dict[str, str]:
        resolved = self.apply_defaults(arguments)
        if self.context_mapping == "selected":
            allowed = set(self.context_parameters)
            selected = {
                k: v for k, v in resolved.items() if k in allowed and v is not None
            }
        else:
            selected = {k: v for k, v in resolved.items() if v is not None}
        return {k: _serialize_context_value(v) for k, v in selected.items()}

    def render_question(self, arguments: Mapping[str, Any]) -> str:
        resolved = self.apply_defaults(arguments)
        if self.question_template:
            tpl = self.question_template
            if "{{" in tpl or "{%" in tpl:
                return PROMPT_ENVIRONMENT.from_string(tpl).render(**resolved)
            return tpl.format(**resolved)
        for key in ("question", "query"):
            val = resolved.get(key)
            if isinstance(val, str) and val.strip():
                return val
        label = self.description or self.tool_name
        return (
            f"Calling tool: {label} with arguments: "
            f"{json.dumps(resolved, ensure_ascii=False, sort_keys=True)}"
        )


def _validate_mcp_collections(
    prompts: list[MCPServerPrompt],
    toolkits: list[MCPExposedToolkit],
    agent_tools: list[MCPAgentTool],
    drivers: list[DriverConfig[Any]],
    parameters: list[MCPServerParameter] | None = None,
) -> None:
    param_names: set[str] = set()
    for param in parameters or []:
        if param.name in param_names:
            raise ValueError(f"Duplicate MCP server parameter name: {param.name!r}")
        param_names.add(param.name)

    prompt_names: set[str] = set()
    for p in prompts:
        if p.name in prompt_names:
            raise ValueError(f"Duplicate MCP prompt name: {p.name!r}")
        prompt_names.add(p.name)

    namespaces: set[str] = set()
    for tk in toolkits:
        ns = tk.effective_namespace()
        if ns in namespaces:
            raise ValueError(f"Duplicate MCP toolkit namespace: {ns!r}")
        namespaces.add(ns)

    tool_names: set[str] = set()
    for at in agent_tools:
        if at.tool_name in tool_names:
            raise ValueError(f"Duplicate MCP agent tool_name: {at.tool_name!r}")
        tool_names.add(at.tool_name)

    driver_ids: set[str] = set()
    for drv in drivers:
        if drv.identifier in driver_ids:
            raise ValueError(f"Duplicate MCP driver identifier: {drv.identifier!r}")
        driver_ids.add(drv.identifier)


class MCPServerCreate(BaseModel):
    server_id: str | None = Field(
        default=None,
        description="Optional URL-safe server identifier; generated from `name` if omitted.",
    )
    name: str = Field(min_length=1)
    description: str | None = None
    instructions: str | None = None
    version: str = Field(default="1.0.0", min_length=1)
    enabled: bool = True
    parameters: list[MCPServerParameter] = Field(
        default_factory=list,
        description="Server-level parameters injected into wrapped agent and toolkit execution context.",
    )
    prompts: list[MCPServerPrompt] = Field(default_factory=list)
    toolkits: list[MCPExposedToolkit] = Field(default_factory=list)
    agent_tools: list[MCPAgentTool] = Field(default_factory=list)
    drivers: list[ValidatedDriverConfig] = Field(default_factory=list)

    @field_validator("server_id")
    @classmethod
    def check_server_id(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        return validate_server_id(value)

    @model_validator(mode="after")
    def check_uniqueness(self) -> "MCPServerCreate":
        _validate_mcp_collections(
            self.prompts,
            self.toolkits,
            self.agent_tools,
            self.drivers,
            self.parameters,
        )
        return self


class MCPServerUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1)
    description: str | None = None
    instructions: str | None = None
    version: str | None = Field(default=None, min_length=1)
    enabled: bool | None = None
    parameters: list[MCPServerParameter] | None = None
    prompts: list[MCPServerPrompt] | None = None
    toolkits: list[MCPExposedToolkit] | None = None
    agent_tools: list[MCPAgentTool] | None = None
    drivers: list[ValidatedDriverConfig] | None = None


class MCPServerRecord(BaseModel):
    account: str
    server_id: str
    name: str
    description: str | None = None
    instructions: str | None = None
    version: str = "1.0.0"
    enabled: bool = True
    parameters: list[MCPServerParameter] = Field(default_factory=list)
    prompts: list[MCPServerPrompt] = Field(default_factory=list)
    toolkits: list[MCPExposedToolkit] = Field(default_factory=list)
    agent_tools: list[MCPAgentTool] = Field(default_factory=list)
    drivers: list[Any] = Field(default_factory=list)
    created: datetime | None = None
    modified: datetime | None = None

    def injected_context_parameters(self) -> dict[str, str]:
        return {
            param.name: param.value
            for param in self.parameters
            if param.inject_in_context
        }


class MCPToolPreview(BaseModel):
    name: str
    description: str | None = None
    input_schema: dict[str, Any]
    source_type: Literal["toolkit", "agent"]
    source_id: str


# ---------------------------------------------------------------------------
# A2A Server Models
# ---------------------------------------------------------------------------


class A2AServerSkill(BaseModel):
    """Exposes an existing Hyperforge agent as an enabled skill on an A2A Server."""

    id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    name: str | None = None
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    input_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    output_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_arguments: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def check_skill_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("A2AServerSkill id must not be blank")
        return cleaned


def _validate_a2a_skills(
    skills: list[A2AServerSkill], default_skill_id: str | None
) -> None:
    seen: set[str] = set()
    for skill in skills:
        if skill.id in seen:
            raise ValueError(f"Duplicate A2A skill id: {skill.id!r}")
        seen.add(skill.id)
    if default_skill_id is not None and default_skill_id not in seen:
        raise ValueError(
            f"default_skill_id {default_skill_id!r} does not match any configured skill"
        )


class A2AServerCreate(BaseModel):
    server_id: str | None = Field(
        default=None,
        description="Optional URL-safe server identifier; generated from `name` if omitted.",
    )
    name: str = Field(min_length=1)
    description: str = ""
    version: str = Field(default="1.0.0", min_length=1)
    enabled: bool = True
    provider_organization: str = "Nuclia"
    provider_url: str = "https://nuclia.com"
    default_input_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_output_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_skill_id: str | None = None
    allowed_forwarded_headers: list[str] = Field(default_factory=list)
    skills: list[A2AServerSkill] = Field(default_factory=list)

    @field_validator("server_id")
    @classmethod
    def check_server_id(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        return validate_server_id(value)

    @model_validator(mode="after")
    def check_skills(self) -> "A2AServerCreate":
        _validate_a2a_skills(self.skills, self.default_skill_id)
        return self


class A2AServerUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1)
    description: str | None = None
    version: str | None = Field(default=None, min_length=1)
    enabled: bool | None = None
    provider_organization: str | None = None
    provider_url: str | None = None
    default_input_modes: list[str] | None = None
    default_output_modes: list[str] | None = None
    default_skill_id: str | None = None
    clear_default_skill_id: bool = False
    allowed_forwarded_headers: list[str] | None = None
    skills: list[A2AServerSkill] | None = None


class A2AServerRecord(BaseModel):
    account: str
    server_id: str
    name: str
    description: str = ""
    version: str = "1.0.0"
    enabled: bool = True
    provider_organization: str = "Nuclia"
    provider_url: str = "https://nuclia.com"
    default_input_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_output_modes: list[str] = Field(default_factory=lambda: ["text/plain"])
    default_skill_id: str | None = None
    allowed_forwarded_headers: list[str] = Field(default_factory=list)
    skills: list[A2AServerSkill] = Field(default_factory=list)
    created: datetime | None = None
    modified: datetime | None = None
