import ast
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from RestrictedPython import compile_restricted

from hyperforge.models import Rules


def default_workflow_parameters() -> dict[str, Any]:
    return {"query": {"type": "string", "description": "User question"}}


def validate_workflow_code(code: str) -> str:
    """Validate Code Mode `workflow_code` syntax and RestrictedPython rules."""
    if not code or not code.strip():
        raise ValueError("workflow_code must not be empty")
    try:
        tree = ast.parse(code, filename="<workflow_code>", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Invalid workflow_code syntax: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                "import statements are not allowed in workflow_code; "
                "safe modules (re, math, datetime, collections, etc.) are pre-imported"
            )

    try:
        compile_restricted(code, filename="<workflow_code>", mode="exec")
    except SyntaxError as exc:
        raise ValueError(
            f"workflow_code violates RestrictedPython rules: {exc}"
        ) from exc
    return code


class WorkflowData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    name: str
    description: str | None
    parameters: dict[str, Any] | None
    rules: Rules | None = Field(default_factory=Rules)
    required: list[str] = Field(default_factory=list)
    execution_mode: Literal["loop", "code"] = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    workflow_code: str | None = None


class WorkflowInput(BaseModel):
    id: str
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    rules: Rules = Field(default_factory=Rules)
    required: list[str] = Field(default_factory=list)
    execution_mode: Literal["loop", "code"] = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    workflow_code: str | None = None

    @model_validator(mode="after")
    def validate_harness_mode(self) -> "WorkflowInput":
        if self.execution_mode == "code":
            if self.workflow_code is None or not self.workflow_code.strip():
                raise ValueError(
                    "workflow_code is required when execution_mode is 'code'"
                )
            validate_workflow_code(self.workflow_code)
        else:
            if (
                "model" in self.harness_config
                and not str(self.harness_config.get("model") or "").strip()
            ):
                raise ValueError(
                    "harness_config.model must not be empty when execution_mode is 'loop'"
                )
            if self.workflow_code is not None and self.workflow_code.strip():
                validate_workflow_code(self.workflow_code)
        return self


class WorkflowUpdate(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    required: list[str] = Field(default_factory=list)
    rules: Rules | None = Field(default_factory=Rules)
    execution_mode: Literal["loop", "code"] | None = None
    harness_config: dict[str, Any] | None = None
    workflow_code: str | None = None

    @model_validator(mode="after")
    def validate_harness_mode(self) -> "WorkflowUpdate":
        if self.execution_mode == "code":
            if self.workflow_code is None or not self.workflow_code.strip():
                raise ValueError(
                    "workflow_code is required when execution_mode is 'code'"
                )
            validate_workflow_code(self.workflow_code)
        else:
            if (
                self.execution_mode == "loop"
                and self.harness_config is not None
                and "model" in self.harness_config
                and not str(self.harness_config.get("model") or "").strip()
            ):
                raise ValueError(
                    "harness_config.model must not be empty when execution_mode is 'loop'"
                )
            if self.workflow_code is not None and self.workflow_code.strip():
                validate_workflow_code(self.workflow_code)
        return self


class WorkflowHarnessUpdate(BaseModel):
    execution_mode: Literal["loop", "code"] = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    workflow_code: str | None = None

    @model_validator(mode="after")
    def validate_harness_mode(self) -> "WorkflowHarnessUpdate":
        if self.execution_mode == "code":
            if self.workflow_code is None or not self.workflow_code.strip():
                raise ValueError(
                    "workflow_code is required when execution_mode is 'code'"
                )
            validate_workflow_code(self.workflow_code)
        else:
            if (
                "model" in self.harness_config
                and not str(self.harness_config.get("model") or "").strip()
            ):
                raise ValueError(
                    "harness_config.model must not be empty when execution_mode is 'loop'"
                )
            if self.workflow_code is not None and self.workflow_code.strip():
                validate_workflow_code(self.workflow_code)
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
