import ast
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator
from RestrictedPython import compile_restricted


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


class MCPExport(BaseModel, extra="forbid"):
    tool_name: str = Field(min_length=1)
    description: str | None = None
    input_schema: dict[str, Any] | None = None

    @field_validator("input_schema")
    @classmethod
    def validate_input_schema(
        cls, schema: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if schema is not None and schema.get("type") != "object":
            raise ValueError("An MCP tool input schema must have type 'object'")
        return schema


class HarnessAgentRecord(BaseModel):
    account: str
    agent_id: str
    memory: dict[str, Any] | None = None
    description: str | None = None
    title: str | None = None
    instructions: str | None = None
    created: datetime
    modified: datetime | None = None
