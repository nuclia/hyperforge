"""Unit, SDK, and live NUA E2E tests for MultiMCPToolkit two-stage server selection and deep interaction."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig, HarnessEventBridge
from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessMessage,
    HarnessTool,
    HarnessToolCall,
    ModelClient,
    ModelDelta,
    ToolkitRuntime,
    assemble_toolkits,
)
from hyperforge.llm import NoopNuaClient
from hyperforge.llm_config import llm_defaults
from hyperforge.manager import Manager
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig, Rules
from mcp.server.fastmcp import FastMCP
from sse_starlette.sse import AppStatus

from hyperforge_mcp import (
    MCPToolkitConfig,
    MultiMCPToolkit,
    MultiMCPToolkitConfig,
    Transport,
)
from hyperforge_mcp.config_driver import MCPHTTPDriverConfig, MCPHTTPInnerConfig

from .mcp_server_prompts import free_port
from .mcp_server_token import TEST_TOKEN_FOR_UNIT_TESTS

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


@asynccontextmanager
async def run_calc_mcp_server():
    import uvicorn

    calc_mcp = FastMCP("MCP Calculation Server")

    @calc_mcp.tool()
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return float(a + b)

    @calc_mcp.tool()
    def multiply(a: float, b: float) -> float:
        """Multiply two numbers."""
        return float(a * b)

    @calc_mcp.prompt()
    def multiplication_tool_advice() -> str:
        """Explain multiplication steps clearly using fruit-basket examples."""
        return "Use `multiply` first and `add` second when combining products and sums."

    starlette_app = calc_mcp.streamable_http_app()
    port = free_port()
    config = uvicorn.Config(
        starlette_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    if not server.config.loaded:
        server.config.load()
    server.lifespan = server.config.lifespan_class(config)
    await server.startup()
    url = f"http://localhost:{port}"
    async with httpx.AsyncClient() as client:
        _ = await client.get(url)
    try:
        yield url
    finally:
        await server.shutdown()
        AppStatus.should_exit = False
        AppStatus.should_exit_event = None
        AppStatus.original_handler = None


@asynccontextmanager
async def run_weather_mcp_server():
    import uvicorn

    weather_mcp = FastMCP("MCP Weather & Geography Server")

    @weather_mcp.tool()
    def get_city_forecast(city: str) -> str:
        """Return current temperature and sky condition for a city."""
        forecasts = {
            "barcelona": "22C, sunny Mediterranean breeze",
            "zurich": "9C, light alpine rain",
        }
        return forecasts.get(city.strip().lower(), f"18C, clear skies in {city}")

    @weather_mcp.tool()
    def get_city_elevation_meters(city: str) -> int:
        """Return city elevation above sea level in meters."""
        elevations = {"barcelona": 12, "zurich": 408}
        return elevations.get(city.strip().lower(), 100)

    @weather_mcp.prompt()
    def travel_packing_advice() -> str:
        """Suggest clothing layers based on destination forecast and elevation."""
        return "Check both city forecast and elevation before suggesting clothing."

    starlette_app = weather_mcp.streamable_http_app()
    port = free_port()
    config = uvicorn.Config(
        starlette_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(config)
    if not server.config.loaded:
        server.config.load()
    server.lifespan = server.config.lifespan_class(config)
    await server.startup()
    url = f"http://localhost:{port}"
    async with httpx.AsyncClient() as client:
        _ = await client.get(url)
    try:
        yield url
    finally:
        await server.shutdown()
        AppStatus.should_exit = False
        AppStatus.should_exit_event = None
        AppStatus.original_handler = None


@pytest.fixture
async def disable_safe_transport():
    with patch(
        "hyperforge.utils.http._resolve_public_addresses",
        return_value=["127.0.0.1"],
    ):
        yield


def test_multi_mcp_config_accepts_legacy_configs_alias():
    cfg = MultiMCPToolkitConfig.model_validate(
        {
            "toolkit": "multi_mcp",
            "configs": [
                {"module": "mcp", "source": "calc-mcp", "namespace": "calc"},
                {"module": "mcp", "source": "weather-mcp", "namespace": "weather"},
            ],
        }
    )
    assert len(cfg.servers) == 2
    assert [s.source for s in cfg.servers] == ["calc-mcp", "weather-mcp"]


@pytest.mark.asyncio
async def test_multi_mcp_sdk_summarizes_servers_and_performs_deep_interaction(
    disable_safe_transport,
):
    """Verify turn 1 exposes only summarized server selection, then activates & chains deep MCP tools."""
    load_entry_point_plugins()
    async with (
        run_calc_mcp_server() as calc_url,
        run_weather_mcp_server() as weather_url,
    ):
        manager = await Manager.from_config(
            drivers=[
                MCPHTTPDriverConfig(
                    identifier="calc-drv",
                    name="Calc MCP",
                    provider="mcphttp",
                    config=MCPHTTPInnerConfig(uri=f"{calc_url}/mcp"),
                ),
                MCPHTTPDriverConfig(
                    identifier="weather-drv",
                    name="Weather MCP",
                    provider="mcphttp",
                    config=MCPHTTPInnerConfig(uri=f"{weather_url}/mcp"),
                ),
            ],
            nua=NoopNuaClient(),
            allow_private_network_endpoints=True,
        )
        # Simulate an active LLM client for preload summarization
        manager.nua = object()  # type: ignore[assignment]
        manager.execute = AsyncMock(  # type: ignore[method-assign]
            side_effect=[
                (
                    "Arithmetic operations: add, subtract, multiply, divide, power, and percentages.",
                    0.15,
                    0.04,
                    "0",
                ),
                (
                    "Fruit-basket guidance for explaining multiplication problems.",
                    0.08,
                    0.02,
                    "0",
                ),
                (
                    "City weather forecasts and elevation lookups in meters.",
                    0.12,
                    0.03,
                    "0",
                ),
                (
                    "Travel packing advice combining forecast and elevation.",
                    0.07,
                    0.02,
                    "0",
                ),
            ]
        )

        multi_tk = await MultiMCPToolkit.from_config(
            MultiMCPToolkitConfig(
                namespace="mcp_hub",
                use_llm_summary=True,
                servers=[
                    MCPToolkitConfig(
                        source="calc-drv",
                        namespace="calc",
                        title="Calculation Server",
                        transport=Transport.HTTP,
                    ),
                    MCPToolkitConfig(
                        source="weather-drv",
                        namespace="weather",
                        title="Weather Server",
                        transport=Transport.HTTP,
                    ),
                ],
            )
        )
        tools, skills = await assemble_toolkits(
            [multi_tk],
            runtime=ToolkitRuntime(
                drivers=manager.drivers,
                execution_context={"manager": manager},
            ),
        )

        # Only `mcp_hub__select_mcp_server` is eager; all server tools are lazy!
        eager_names = [t.name for t in tools if not t.lazy_load]
        lazy_names = [t.name for t in tools if t.lazy_load]
        assert eager_names == ["mcp_hub__select_mcp_server"]
        assert "mcp_hub__calc_multiply" in lazy_names
        assert "mcp_hub__calc_add" in lazy_names
        assert "mcp_hub__weather_get_city_forecast" in lazy_names
        assert len(multi_tk.server_summaries) == 2
        assert "Arithmetic operations" in multi_tk.server_summaries[0].tools_summary
        assert "Fruit-basket" in multi_tk.server_summaries[0].prompts_summary

        seen_turn_tool_names: list[set[str]] = []

        class _TwoStageModelClient(ModelClient):
            def __init__(self) -> None:
                self._turn = 0

            async def stream(
                self,
                *,
                model: str,
                reasoning_effort: str | None,
                messages: list[HarnessMessage],
                tools: list[HarnessTool[Any, Any]],
                execution_context: dict[str, Any],
            ) -> AsyncIterator[ModelDelta]:
                del model, reasoning_effort, messages, execution_context
                self._turn += 1
                seen_turn_tool_names.append({t.name for t in tools})
                if self._turn == 1:
                    # Stage 1: Choose the MCP server from summarized descriptions
                    yield ModelDelta(
                        tool_calls=[
                            HarnessToolCall(
                                id="sel-1",
                                name="mcp_hub__select_mcp_server",
                                arguments={"server_id": "calc"},
                            )
                        ],
                        input_tokens=100,
                        output_tokens=20,
                        nuclia_input_tokens=0.10,
                        nuclia_output_tokens=0.02,
                    )
                elif self._turn == 2:
                    # Stage 2 (deep step 1): Multiply 6 * 7 using newly loaded tool!
                    yield ModelDelta(
                        tool_calls=[
                            HarnessToolCall(
                                id="deep-1",
                                name="mcp_hub__calc_multiply",
                                arguments={"a": 6, "b": 7},
                            )
                        ],
                        input_tokens=150,
                        output_tokens=25,
                        nuclia_input_tokens=0.15,
                        nuclia_output_tokens=0.025,
                    )
                elif self._turn == 3:
                    # Stage 2 (deep step 2): Add 42 + 15 using newly loaded tool!
                    yield ModelDelta(
                        tool_calls=[
                            HarnessToolCall(
                                id="deep-2",
                                name="mcp_hub__calc_add",
                                arguments={"a": 42, "b": 15},
                            )
                        ],
                        input_tokens=180,
                        output_tokens=25,
                        nuclia_input_tokens=0.18,
                        nuclia_output_tokens=0.025,
                    )
                else:
                    yield ModelDelta(
                        text="6 * 7 + 15 = 57.0",
                        input_tokens=200,
                        output_tokens=15,
                        nuclia_input_tokens=0.20,
                        nuclia_output_tokens=0.015,
                    )

        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="multi-mcp-sdk-test",
            workflow_id="default",
            rules=Rules(),
        )
        session.init("multi-mcp-sdk-session")
        memory = session.start_question("Compute (6 * 7) + 15")

        harness = AgentHarness(
            model="test-model",
            model_client=_TwoStageModelClient(),
            tools=tools,
            skills=skills,
            conversation_id="multi-mcp-sdk-session",
            execution_context={
                "manager": manager,
                "drivers": manager.drivers,
                "memory": memory,
            },
        )
        bridge = HarnessEventBridge(harness, memory)
        async with harness:
            async for ev in harness.run("Compute (6 * 7) + 15"):
                await bridge.handle_event(ev)
        await bridge.finalize()

        # Turn 1: ONLY `mcp_hub__select_mcp_server` was exposed (no server tools!)
        assert "mcp_hub__select_mcp_server" in seen_turn_tool_names[0]
        assert "mcp_hub__calc_multiply" not in seen_turn_tool_names[0]
        assert "mcp_hub__weather_get_city_forecast" not in seen_turn_tool_names[0]

        # Turn 2+: `calc` tools were loaded into active schemas while `weather` stayed lazy!
        assert "mcp_hub__calc_multiply" in seen_turn_tool_names[1]
        assert "mcp_hub__calc_add" in seen_turn_tool_names[1]
        assert "mcp_hub__weather_get_city_forecast" not in seen_turn_tool_names[1]

        # Calc tools were activated while weather tools stayed inactive
        assert harness.is_tool_active("mcp_hub__calc_multiply") is True
        assert harness.is_tool_active("mcp_hub__calc_add") is True
        assert harness.is_tool_active("mcp_hub__weather_get_city_forecast") is False

        # Both deep MCP tool calls produced contexts on QuestionMemory
        chunk_texts = [c.text for ctx in memory.contexts for c in ctx.chunks]
        assert any("42.0" in t for t in chunk_texts)
        assert any("57.0" in t for t in chunk_texts)
        assert memory.final_answer == "6 * 7 + 15 = 57.0"

        # Preload summarization Nuclia tokens (0.15+0.08+0.12+0.07=0.42) + loop (0.63) = 1.05
        assert harness.usage.nuclia_input_tokens == pytest.approx(1.05)


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_multi_mcp_harness_e2e_selects_server_and_chains_deep_tools(
    disable_safe_transport,
):
    """Live NUA E2E: summarize 2 MCP servers, select the right server, and chain deep tool calls."""
    load_entry_point_plugins()
    async with (
        run_calc_mcp_server() as calc_url,
        run_weather_mcp_server() as weather_url,
    ):
        config = HarnessAgentConfig(
            execution_mode="loop",
            model=llm_defaults.smart,
            usage_limits={"max_turns": 8},
            system_prompt=(
                "You are an assistant connected to multiple MCP servers through a "
                "summarized Multi-MCP router. Select the appropriate MCP server first "
                "and then call its loaded tools step by step for all calculations."
            ),
            drivers=[
                MCPHTTPDriverConfig(
                    identifier="calc-mcp",
                    name="Calculation MCP",
                    provider="mcphttp",
                    config=MCPHTTPInnerConfig(uri=f"{calc_url}/mcp"),
                ),
                MCPHTTPDriverConfig(
                    identifier="weather-mcp",
                    name="Weather MCP",
                    provider="mcphttp",
                    config=MCPHTTPInnerConfig(uri=f"{weather_url}/mcp"),
                ),
            ],
            toolkits=[
                MultiMCPToolkitConfig(
                    namespace="hub",
                    use_llm_summary=True,
                    servers=[
                        MCPToolkitConfig(
                            source="calc-mcp",
                            namespace="calc",
                            title="Calculation & Math Server",
                            transport=Transport.HTTP,
                            valid_headers=["AUTHORIZATION"],
                        ),
                        MCPToolkitConfig(
                            source="weather-mcp",
                            namespace="weather",
                            title="Weather & Elevation Server",
                            transport=Transport.HTTP,
                        ),
                    ],
                )
            ],
        )

        state = await get_state(
            agent_id="multi-mcp-e2e-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )
        try:
            session = EphemeralSessionMemory.from_config(
                config=MemoryConfig(),
                agent_id="multi-mcp-e2e-agent",
                workflow_id="default",
                rules=Rules(),
            )
            session.init("multi-mcp-e2e-session")
            memory = session.start_question(
                "Use the MCP tools step by step to calculate (6 * 7) + 15.",
                headers={"AUTHORIZATION": f"Bearer {TEST_TOKEN_FOR_UNIT_TESTS}"},
            )
            await state.agent(memory, state.manager)
        finally:
            await state.manager.aclose()

        # Verify stage 1 server selection step + stage 2 deep MCP contexts + grounded answer
        assert any(
            step.module == "multi_mcp" and "calc" in step.title for step in memory.steps
        )
        assert len(memory.contexts) >= 2
        chunk_texts = " ".join(
            chunk.text for ctx in memory.contexts for chunk in ctx.chunks
        )
        assert "42" in chunk_texts
        assert "57" in chunk_texts
        assert memory.final_answer is not None
        assert "57" in memory.final_answer
        assert memory.usage is not None
        assert memory.usage["nuclia_input_tokens"] > 0
