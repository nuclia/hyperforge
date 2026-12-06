"""End-to-end and unit tests for MCPToolkit configured with HarnessAgentConfig."""

from __future__ import annotations

import os
from unittest.mock import patch

import mcp.types as types
import pytest
from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig
from hyperforge.interaction import AragAnswer
from hyperforge.llm_config import llm_defaults
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig, Rule, Rules

from hyperforge_mcp import MCPToolkit, MCPToolkitConfig, Transport
from hyperforge_mcp.config_driver import MCPHTTPDriverConfig, MCPHTTPInnerConfig

from .mcp_server import run
from .mcp_server_no_prompt import run_mcp_server_no_prompt
from .mcp_server_prompts import run_mcp_server_prompt
from .mcp_server_token import (
    TEST_TOKEN_FOR_UNIT_TESTS,
    run_mcp_server_with_token_auth,
)

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


@pytest.mark.asyncio
async def test_mcp_toolkit_preserves_array_item_schema():
    toolkit = MCPToolkit(MCPToolkitConfig(source="mcphttp-01"))
    toolkit.tools = toolkit._filter_compatible_tools(
        [
            types.Tool(
                name="search_repos",
                description="Search repositories",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "repo_types": {
                            "type": "array",
                            "description": "Repository types to search",
                            "items": {"type": "string", "enum": ["model", "dataset"]},
                        }
                    },
                },
            )
        ]
    )
    built = await toolkit.get_tools()

    assert built[0].parameters["properties"]["repo_types"] == {
        "type": "array",
        "description": "Repository types to search",
        "items": {"type": "string", "enum": ["model", "dataset"]},
    }


@pytest.fixture
async def disable_safe_transport():
    with patch(
        "hyperforge.utils.http._resolve_public_addresses",
        return_value=["127.0.0.1"],
    ):
        yield


async def _run_harness_mcp_question(
    uri: str,
    question: str,
    *,
    headers: dict[str, str] | None = None,
    preload_prompt_skills: bool = False,
):
    load_entry_point_plugins()
    rules = Rules(rules=[Rule(prompt="Be polite")])
    config = HarnessAgentConfig(
        execution_mode="loop",
        model=llm_defaults.smart,
        system_prompt=(
            "You are a precise assistant. Use the available MCP calculation tools "
            "to compute exact numerical answers, and follow any loaded or preloaded "
            "MCP prompt skill instructions."
        ),
        rules=rules,
        drivers=[
            MCPHTTPDriverConfig(
                identifier="mcphttp-01",
                name="mcphttp",
                provider="mcphttp",
                config=MCPHTTPInnerConfig(uri=uri),
            )
        ],
        toolkits=[
            MCPToolkitConfig(
                source="mcphttp-01",
                namespace="calc",
                transport=Transport.HTTP,
                valid_headers=["AUTHORIZATION"],
                preload_prompt_skills=preload_prompt_skills,
            )
        ],
    )

    answers: list[AragAnswer] = []

    async def callback(obj: AragAnswer) -> None:
        answers.append(obj)

    state = await get_state(
        agent_id="mcp-harness-agent",
        config=config,
        external_nua_api_key=NUA_KEY,
        allow_private_network_endpoints=True,
    )
    try:
        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="mcp-harness-agent",
            workflow_id="default",
            rules=rules,
        )
        session.init("mcp-harness-session")
        question_memory = session.start_question(question, headers=headers or {})
        question_memory.set_callback_fn(callback)
        await state.agent(question_memory, state.manager)
        return question_memory, answers
    finally:
        await state.manager.aclose()


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_mcp_client(disable_safe_transport):
    async with run() as url:
        q1_memory, _ = await _run_harness_mcp_question(
            f"{url}/mcp", "How much is 2 + 2?"
        )
        assert all(step.error is None for step in q1_memory.steps)
        assert any("calc__add" in step.title for step in q1_memory.steps)
        assert q1_memory.final_answer and "4" in q1_memory.final_answer

        q2_memory, _ = await _run_harness_mcp_question(
            f"{url}/mcp", "How much is 2 + 2? and also 6 / 3?"
        )
        assert all(step.error is None for step in q2_memory.steps)
        assert q2_memory.final_answer is not None
        assert "4" in q2_memory.final_answer
        assert "2" in q2_memory.final_answer


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_mcp_client_headers(disable_safe_transport):
    async with run_mcp_server_with_token_auth() as url:
        question_memory, _ = await _run_harness_mcp_question(
            f"{url}/mcp",
            "How much is 2 + 2?",
            headers={"AUTHORIZATION": f"Bearer {TEST_TOKEN_FOR_UNIT_TESTS}"},
        )
        assert question_memory.final_answer and "4" in question_memory.final_answer


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_mcp_client_prompt(disable_safe_transport):
    async with run_mcp_server_prompt() as url:
        question_memory, _ = await _run_harness_mcp_question(
            f"{url}/mcp",
            "How much is 2 * 5?",
            headers={"AUTHORIZATION": f"Bearer {TEST_TOKEN_FOR_UNIT_TESTS}"},
            preload_prompt_skills=True,
        )
        assert question_memory.final_answer and "10" in question_memory.final_answer
        lower = question_memory.final_answer.lower()
        assert any(fruit in lower for fruit in ("apple", "banana", "basket", "fruit"))


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_mcp_client_no_prompt(disable_safe_transport):
    async with run_mcp_server_no_prompt() as url:
        question_memory, _ = await _run_harness_mcp_question(
            f"{url}/mcp",
            "How much is 2 * 5?",
            headers={"AUTHORIZATION": f"Bearer {TEST_TOKEN_FOR_UNIT_TESTS}"},
            preload_prompt_skills=True,
        )
        assert question_memory.final_answer and "10" in question_memory.final_answer
