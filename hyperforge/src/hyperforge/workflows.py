from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from hyperforge.models import Rules


def default_workflow_parameters() -> dict[str, Any]:
    return {"query": {"type": "string", "description": "User question"}}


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


class WorkflowUpdate(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    required: list[str] = Field(default_factory=list)
    rules: Rules | None = Field(default_factory=Rules)
    execution_mode: Literal["loop", "code"] | None = None
    harness_config: dict[str, Any] | None = None
    workflow_code: str | None = None


class WorkflowHarnessUpdate(BaseModel):
    execution_mode: Literal["loop", "code"] = "loop"
    harness_config: dict[str, Any] = Field(default_factory=dict)
    workflow_code: str | None = None


class RetrievalAgent(BaseModel):
    account: str
    agent_id: str
    memory: dict[str, Any] | None = None
    description: str | None = None
    title: str | None = None
    instructions: str | None = None
    created: datetime
    modified: datetime | None = None
