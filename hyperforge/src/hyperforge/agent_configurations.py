import ast
from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from RestrictedPython import compile_restricted

from hyperforge.models import Rules

ExecutionMode = Literal["loop", "code"]


def default_configuration_parameters() -> dict[str, Any]:
    return {"query": {"type": "string", "description": "User question"}}


def validate_agent_code(code: str) -> str:
    """Validate Code Mode `code` syntax and RestrictedPython rules."""
    if not code or not code.strip():
        raise ValueError("code must not be empty")
    try:
        tree = ast.parse(code, filename="<code>", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Invalid code syntax: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                "import statements are not allowed in code; "
                "safe modules (re, math, datetime, collections, etc.) are pre-imported"
            )

    try:
        compile_restricted(code, filename="<code>", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"code violates RestrictedPython rules: {exc}") from exc
    return code


def _validate_execution_settings(
    execution_mode: ExecutionMode | None,
    harness_config: dict[str, Any] | None,
    code: str | None,
) -> None:
    if execution_mode == "code" and (code is None or not code.strip()):
        raise ValueError("code is required when execution_mode is 'code'")
    if (
        execution_mode == "loop"
        and harness_config is not None
        and "model" in harness_config
        and not str(harness_config.get("model") or "").strip()
    ):
        raise ValueError(
            "harness_config.model must not be empty when execution_mode is 'loop'"
        )
    if code is not None and code.strip():
        validate_agent_code(code)


class AgentConfiguration(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str
    description: str | None
    parameters: dict[str, Any] | None
    rules: Rules | None = Field(default_factory=Rules)
    required: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    code: str | None = None


class AgentConfigurationCreate(AgentConfiguration):
    model_config = ConfigDict(extra="forbid")

    description: str | None = None
    parameters: dict[str, Any] | None = None
    rules: Rules = Field(default_factory=Rules)

    @model_validator(mode="after")
    def validate_harness_mode(self) -> Self:
        _validate_execution_settings(
            self.execution_mode, self.harness_config, self.code
        )
        return self


class AgentConfigurationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]
    required: list[str] = Field(default_factory=list)
    rules: Rules | None = Field(default_factory=Rules)
    execution_mode: ExecutionMode | None = None
    harness_config: dict[str, Any] | None = None
    code: str | None = None

    @model_validator(mode="after")
    def validate_harness_mode(self) -> Self:
        _validate_execution_settings(
            self.execution_mode, self.harness_config, self.code
        )
        return self


class AgentHarnessUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_mode: ExecutionMode = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    code: str | None = None

    @model_validator(mode="after")
    def validate_harness_mode(self) -> Self:
        _validate_execution_settings(
            self.execution_mode, self.harness_config, self.code
        )
        return self


class HarnessAgentRecord(BaseModel):
    account: str
    agent_id: str
    memory: dict[str, Any] | None = None
    description: str | None = None
    title: str | None = None
    instructions: str | None = None
    created: datetime
    modified: datetime | None = None
