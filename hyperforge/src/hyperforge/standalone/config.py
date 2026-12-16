"""Standalone agent configuration."""

from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

from hyperforge.agent_configurations import MCPExport
from hyperforge.harness.config import HarnessAgentConfig
from hyperforge.llm_config import llm_defaults


class StandaloneMCPAuthConfig(BaseModel):
    """Optional OAuth/JWT protection for the standalone MCP endpoint."""

    enabled: bool = False
    authorization_server: str | None = None
    protected_resource_metadata_url: str | None = None
    protected_resource: str | None = None
    scopes_supported: list[str] = Field(default_factory=list)
    required_scopes: list[str] = Field(default_factory=list)
    jwks_url: str | None = None
    issuer: str | None = None
    audience: str | None = None

    @model_validator(mode="after")
    def validate_enabled_config(self) -> Self:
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


class StandaloneMCPExport(MCPExport):
    auth: StandaloneMCPAuthConfig | None = None


class StandaloneAgentConfig(HarnessAgentConfig):
    """One agent's harness settings and optional MCP export."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    model: str = Field(default_factory=lambda: llm_defaults.smart)
    mcp: StandaloneMCPExport | None = None

    def to_harness_config(self) -> HarnessAgentConfig:
        return HarnessAgentConfig.model_construct(
            **{name: getattr(self, name) for name in HarnessAgentConfig.model_fields}
        )


StandaloneConfig = TypeAdapter(dict[str, StandaloneAgentConfig])
