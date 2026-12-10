"""Standalone agent configuration and compatibility with older config files."""

from typing import Any, Dict, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)

from hyperforge.configure import (
    get_driver_config_klass,
    get_toolkit_config_klass,
)
from hyperforge.driver import DriverConfig
from hyperforge.harness.config import HarnessAgentConfig
from hyperforge.harness_sdk import AgentSkill, ToolkitConfig, UsageLimits
from hyperforge.llm_config import llm_defaults
from hyperforge.models import Rules
from hyperforge.procedural import ProceduralGuidanceConfig
from hyperforge.prompts import PromptConfig
from hyperforge.workflows import (
    WorkflowData,
    default_workflow_parameters,
    validate_workflow_code,
)


class StandaloneMCPAuthConfig(BaseModel):
    """Optional OAuth/JWT protection for the standalone MCP endpoint."""

    enabled: bool = False
    authorization_server: Optional[str] = None
    protected_resource_metadata_url: Optional[str] = None
    protected_resource: Optional[str] = None
    scopes_supported: list[str] = Field(default_factory=list)
    required_scopes: list[str] = Field(default_factory=list)
    jwks_url: Optional[str] = None
    issuer: Optional[str] = None
    audience: Optional[str] = None

    @model_validator(mode="after")
    def validate_enabled_config(self):
        if not self.enabled:
            return self

        missing = []
        if self.authorization_server is None:
            missing.append("authorization_server")
        if self.jwks_url is None:
            missing.append("jwks_url")
        if missing:
            raise ValueError(
                f"Missing required MCP auth setting(s) when enabled: {', '.join(missing)}"
            )
        return self


class StandaloneMCPExport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1)
    description: str | None = None
    input_schema: dict[str, Any] | None = None
    auth: StandaloneMCPAuthConfig | None = None

    @field_validator("input_schema")
    @classmethod
    def validate_input_schema(
        cls, schema: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if schema is not None and schema.get("type") != "object":
            raise ValueError("An MCP tool input schema must have type 'object'")
        return schema


class FlatAgentConfig(HarnessAgentConfig):
    """One agent's harness settings and optional MCP export."""

    model_config = ConfigDict(extra="forbid", serialize_by_alias=True)

    title: str | None = None
    model: str = Field(default_factory=lambda: llm_defaults.smart)
    workflow_code: str | None = Field(default=None, alias="code")
    mcp: StandaloneMCPExport | None = None

    def to_harness_config(self) -> HarnessAgentConfig:
        return HarnessAgentConfig.model_construct(
            **{name: getattr(self, name) for name in HarnessAgentConfig.model_fields}
        )


class WorkflowConfig(BaseModel):
    """Configuration for a single named Harness workflow in standalone mode."""

    model_config = ConfigDict(extra="forbid")

    name: str = "default"
    description: Optional[str] = None
    parameters: Optional[dict[str, Any]] = None
    required: list[str] = Field(default_factory=list)
    rules: Rules = Field(default_factory=Rules)

    execution_mode: Literal["loop", "code"] = "loop"
    model: Optional[str] = None
    system_prompt: Optional[str] = None
    toolkits: list[ToolkitConfig] = Field(default_factory=list)
    skills: list[AgentSkill] = Field(default_factory=list)
    workflow_code: Optional[str] = None
    feedback_enabled: bool = False
    codemode_enabled: bool = False
    usage_limits: UsageLimits = Field(default_factory=UsageLimits)
    procedural_guidance: Optional[ProceduralGuidanceConfig] = None

    @model_validator(mode="after")
    def validate_mode(self) -> "WorkflowConfig":
        if self.execution_mode == "code":
            if self.workflow_code is None or not self.workflow_code.strip():
                raise ValueError(
                    "workflow_code is required when execution_mode is 'code'"
                )
            validate_workflow_code(self.workflow_code)
        elif self.workflow_code is not None and self.workflow_code.strip():
            validate_workflow_code(self.workflow_code)
        return self

    def as_workflow_data(self, workflow_id: str) -> WorkflowData:
        return WorkflowData(
            id=workflow_id,
            name=self.name,
            description=self.description,
            parameters=(
                self.parameters
                if self.parameters is not None
                else default_workflow_parameters()
            ),
            rules=self.rules,
            required=self.required,
            execution_mode=self.execution_mode,
            workflow_code=self.workflow_code,
        )

    @field_validator("toolkits", mode="before")
    @classmethod
    def validate_toolkits(cls, value: list[Any]) -> list[ToolkitConfig]:
        if not value:
            return []
        return [
            item
            if isinstance(item, ToolkitConfig)
            else get_toolkit_config_klass(item["toolkit"]).model_validate(item)
            for item in value
        ]

    @field_serializer("toolkits")
    def serialize_toolkits(self, toolkits: list[BaseModel]) -> list[Dict[str, Any]]:
        return [tk.model_dump() for tk in toolkits]


class StandAloneAgentConfig(BaseModel):
    """Configuration for a single agent instance."""

    model_config = ConfigDict(extra="forbid")

    title: Optional[str] = None
    description: Optional[str] = None
    instructions: Optional[str] = None

    drivers: list[DriverConfig[Any]] = Field(default_factory=list)
    rules: Rules = Field(default_factory=Rules)
    workflows: dict[str, WorkflowConfig] = Field(default_factory=dict)
    prompts: list[PromptConfig] = Field(default_factory=list)
    skills: list[AgentSkill] = Field(default_factory=list)
    mcp_auth: Optional[StandaloneMCPAuthConfig] = None

    @field_validator("drivers", mode="before")
    @classmethod
    def validate_drivers(cls, value: list[Dict[str, Any]]):
        if len(value) == 0:
            return []
        if all(isinstance(agent, DriverConfig) for agent in value):
            return value
        result = []
        for agent_config in value:
            module = agent_config["provider"]
            agent_klass = get_driver_config_klass(module)
            result.append(agent_klass.model_validate(agent_config))

        return result

    @field_serializer("drivers")
    def serialize_drivers(self, agents: list[DriverConfig]) -> list[Dict[str, Any]]:
        return [agent.model_dump() for agent in agents]


StandaloneAgentConfig = FlatAgentConfig | StandAloneAgentConfig
StandaloneConfig = TypeAdapter(dict[str, StandaloneAgentConfig])
