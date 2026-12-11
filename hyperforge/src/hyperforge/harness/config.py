import datetime
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    TypeAdapter,
    field_serializer,
    field_validator,
    model_validator,
)

from hyperforge.agent_configurations import MCPExport, validate_agent_code
from hyperforge.configure import (
    get_driver_config_klass,
    get_toolkit_config_klass,
)
from hyperforge.driver import DriverConfig
from hyperforge.harness_sdk import (
    SYSTEM_PROMPT,
    AgentSkill,
    CodeModeLimits,
    ReasoningEffort,
    ToolkitConfig,
    UsageLimits,
)
from hyperforge.llm_config import llm_defaults
from hyperforge.models import MemoryConfig, Rules
from hyperforge.procedural import ProceduralGuidanceConfig
from hyperforge.prompts import PromptConfig


class HarnessSettings(BaseModel):
    execution_mode: Literal["loop", "code"] = "loop"
    model: str = ""
    description: str | None = None
    code: str | None = None
    prompt_id: str | None = None
    expose_prompts_as_skills: bool = False
    codemode_enabled: bool = False
    codemode_limits: CodeModeLimits | None = None
    system_prompt: str = SYSTEM_PROMPT
    reasoning_effort: ReasoningEffort | None = None
    disabled_core_tools: list[str] = Field(default_factory=list)
    feedback_enabled: bool = False
    usage_limits: UsageLimits = Field(default_factory=UsageLimits)
    procedural_guidance: ProceduralGuidanceConfig | None = None
    rules: Rules = Field(default_factory=Rules)

    @model_validator(mode="after")
    def validate_execution_mode(self) -> "HarnessSettings":
        if self.execution_mode == "loop" and not self.model.strip():
            raise ValueError("model is required when execution_mode is 'loop'")
        if self.execution_mode == "code":
            if self.code is None or not self.code.strip():
                raise ValueError("code is required when execution_mode is 'code'")
            validate_agent_code(self.code)
        return self


class AgentConfiguration(HarnessSettings, extra="forbid"):
    """Editable agent metadata and execution settings."""

    title: str | None = None
    model: str = Field(default_factory=lambda: llm_defaults.smart)
    enabled_skills: list[str] = Field(default_factory=list)
    mcp: MCPExport | None = None


class HarnessAgentConfig(HarnessSettings):
    toolkits: list[ToolkitConfig] = Field(default_factory=list)
    drivers: list[DriverConfig] = Field(default_factory=list)
    skills: list[AgentSkill] = Field(default_factory=list)
    prompts: list[PromptConfig] = Field(default_factory=list)
    procedural_graph_version_id: str | None = None
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    @field_validator("toolkits", mode="before")
    @classmethod
    def validate_toolkits(cls, value: list[Any]) -> list[ToolkitConfig]:
        return [
            item
            if isinstance(item, ToolkitConfig)
            else get_toolkit_config_klass(item["toolkit"]).model_validate(item)
            for item in value
        ]

    @field_validator("drivers", mode="before")
    @classmethod
    def validate_drivers(cls, value: list[Any]) -> list[DriverConfig]:
        return [
            item
            if isinstance(item, DriverConfig)
            else get_driver_config_klass(item["provider"]).model_validate(item)
            for item in value
        ]

    @field_serializer("toolkits", "drivers")
    def serialize_config_items(self, items: list[BaseModel]) -> list[dict[str, Any]]:
        return [item.model_dump() for item in items]

    def is_empty(self) -> bool:
        return (
            len(self.drivers) == 0
            and len(self.toolkits) == 0
            and len(self.skills) == 0
            and self.procedural_guidance is None
            and not (self.code and self.code.strip())
        )


class HarnessAgentExportV2(BaseModel):
    version: Literal["2"] = Field(default="2")
    agent_config: HarnessAgentConfig | None = None
    mcp: MCPExport | None = None
    agent_configurations: dict[str, HarnessAgentConfig] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("agent_configurations", "agent_config_workflows"),
    )
    skills: list[AgentSkill] = Field(default_factory=list)
    prompts: list[PromptConfig] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        description="Timestamp of when the export was created in UTC",
    )

    def single_configuration(self) -> HarnessAgentConfig | None:
        configs = dict(self.agent_configurations)
        if self.agent_config is not None:
            configs.setdefault("default", self.agent_config)
        return next(iter(configs.values())) if len(configs) == 1 else None


def _export_union_adapter() -> TypeAdapter[HarnessAgentExportV2]:
    return TypeAdapter(HarnessAgentExportV2)
