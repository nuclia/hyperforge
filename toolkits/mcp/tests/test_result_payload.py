from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import mcp.types as types
import pytest
from hyperforge.harness_sdk import HarnessEventType, ToolCallContext

from hyperforge_mcp import MCPToolkit, MCPToolkitConfig


def test_payload_limits_are_visible_in_kb_with_friendly_defaults():
    config = MCPToolkitConfig(source="test-source")
    schema = MCPToolkitConfig.model_json_schema()["properties"]

    assert config.max_tool_result_kb == 64
    assert config.max_tool_result_item_kb == 16
    assert schema["max_tool_result_kb"]["title"] == "Maximum tool result (KB)"
    assert "widget" not in schema["max_tool_result_kb"]
    assert "max_tool_result_bytes" not in schema


def test_legacy_byte_limits_are_migrated_to_kb():
    config = MCPToolkitConfig.model_validate(
        {
            "source": "test-source",
            "max_tool_result_bytes": 65 * 1024,
            "max_tool_result_item_bytes": 17 * 1024,
        }
    )

    assert config.max_tool_result_kb == 65
    assert config.max_tool_result_item_kb == 17
    assert "max_tool_result_bytes" not in config.model_dump()


async def run_tool_result(result: types.CallToolResult, resource_result=None):
    toolkit = MCPToolkit(
        MCPToolkitConfig(
            source="test-source",
            max_tool_result_kb=1,
            max_tool_result_item_kb=1,
        )
    )
    session = AsyncMock()
    session.call_tool.return_value = result
    if resource_result is not None:
        session.read_resource.return_value = resource_result

    emitted_steps: list[dict[str, Any]] = []

    async def emit(event_type, payload, **_kwargs):
        if event_type == HarnessEventType.WORKFLOW_STEP:
            emitted_steps.append(payload)

    fake_harness = SimpleNamespace(execution_context={}, emit=emit)
    call_ctx = ToolCallContext(
        harness=fake_harness,  # type: ignore[arg-type]
        name="search",
        id="call-1",
    )
    with pytest.raises(ValueError) as exc_info:
        await toolkit.call_mcp_session_tool(call_ctx, session, "search", {})
    return str(exc_info.value), emitted_steps


def rejection_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in steps if s.get("title") == "MCP: Tool result rejected"]


@pytest.mark.asyncio
async def test_rejects_an_oversized_text_result():
    error_text, steps = await run_tool_result(
        types.CallToolResult(
            content=[types.TextContent(type="text", text="x" * 2048)],
            isError=False,
        )
    )

    assert "safety budget" in error_text
    assert "x" * 2048 not in error_text
    rejected = rejection_steps(steps)
    assert len(rejected) == 1
    assert "observed_bytes=2048" in rejected[0]["value"]


@pytest.mark.asyncio
async def test_rejects_oversized_structured_content():
    oversized = "x" * 2048
    error_text, steps = await run_tool_result(
        types.CallToolResult(
            content=[types.TextContent(type="text", text="small")],
            structuredContent={"data": oversized},
            isError=False,
        )
    )

    assert "safety budget" in error_text
    assert oversized not in error_text
    assert len(rejection_steps(steps)) == 1


@pytest.mark.asyncio
async def test_rejects_multiple_text_blocks_over_total_limit():
    error_text, steps = await run_tool_result(
        types.CallToolResult(
            content=[
                types.TextContent(type="text", text="x" * 600),
                types.TextContent(type="text", text="y" * 600),
            ],
            isError=False,
        )
    )

    assert "safety budget" in error_text
    assert "x" * 600 not in error_text
    assert "y" * 600 not in error_text
    assert len(rejection_steps(steps)) == 1


@pytest.mark.asyncio
async def test_rejects_linked_resources_over_total_limit():
    error_text, steps = await run_tool_result(
        types.CallToolResult(
            content=[
                types.ResourceLink(
                    type="resource_link", name="report", uri="resource://report"
                )
            ],
            isError=False,
        ),
        types.ReadResourceResult(
            contents=[
                types.TextResourceContents(uri="resource://one", text="x" * 600),
                types.TextResourceContents(uri="resource://two", text="y" * 600),
            ]
        ),
    )

    assert "safety budget" in error_text
    assert "x" * 600 not in error_text
    assert "y" * 600 not in error_text
    assert len(rejection_steps(steps)) == 1


@pytest.mark.asyncio
async def test_adds_a_safe_error_to_history_for_retry():
    error_text, steps = await run_tool_result(
        types.CallToolResult(
            content=[types.TextContent(type="text", text="x" * 2048)],
            isError=True,
        )
    )

    assert "safety budget" in error_text
    assert "x" * 2048 not in error_text
    assert len(rejection_steps(steps)) == 1
