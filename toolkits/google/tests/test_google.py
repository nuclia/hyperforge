"""Tests for GoogleSearchToolkit evaluated with AgentHarness SDK and HarnessAgent."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from hyperforge.configure import (
    get_driver_config_instance,
    load_all_configurations,
    load_entry_point_plugins,
)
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
from hyperforge.llm_config import llm_defaults
from hyperforge.manager import Manager
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import ExternalUsageOperation, MemoryConfig, Rules
from nuclia.lib.nua import AsyncNuaClient

from hyperforge_google import (
    GoogleDriverConfig,
    GoogleInnerConfig,
    GoogleSearchToolkit,
    GoogleSearchToolkitConfig,
)

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")

VERTEX_CREDENTIALS = json.dumps(
    {
        "type": "authorized_user",
        "client_id": "DUMMY",
        "client_secret": "DUMMY",
        "refresh_token": "DUMMY",
        "quota_project_id": "dummy-project",
        "token": "DUMMY",
        "expiry": "2999-01-01T00:00:00Z",
    }
)

DRIVERS = [
    {
        "provider": "google",
        "identifier": "google-01",
        "name": "google",
        "config": {
            "vertexai": True,
            "credentials": VERTEX_CREDENTIALS,
        },
    },
]


class _ScriptedSearchLoopModel(ModelClient):
    """Deterministic ModelClient driving AgentHarness SDK through a Google search turn."""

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
        del model, reasoning_effort, messages, tools, execution_context
        self._turn += 1
        if self._turn == 1:
            yield ModelDelta(
                tool_calls=[
                    HarnessToolCall(
                        id="call-g1",
                        name="gsearch__internet_search",
                        arguments={"question": "What is Nuclia?"},
                    )
                ],
                input_tokens=120,
                output_tokens=25,
                nuclia_input_tokens=0.12,
                nuclia_output_tokens=0.025,
                model_input_tokens=120,
                model_output_tokens=25,
            )
        else:
            yield ModelDelta(
                text="Nuclia is Progress Software's Agentic RAG-as-a-Service platform.",
                input_tokens=340,
                output_tokens=40,
                nuclia_input_tokens=0.34,
                nuclia_output_tokens=0.04,
                model_input_tokens=340,
                model_output_tokens=40,
            )


@pytest.mark.asyncio
@pytest.mark.vcr(
    cassette_library_dir=str(Path(__file__).parent / "cassettes/test_google"),
    path_transformer=lambda _: "test_google.yaml",
    ignore_localhost=True,
    match_on=["scheme", "host", "port", "path"],
)
async def test_google_harness_sdk(monkeypatch: pytest.MonkeyPatch):
    """Evaluate GoogleSearchToolkit directly with the AgentHarness SDK and HarnessEventBridge."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "dummy-project")
    load_all_configurations("hyperforge_google")

    nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
    manager = await Manager.from_config(
        drivers=[get_driver_config_instance(d) for d in DRIVERS],
        nua=nua,
    )

    tk = await GoogleSearchToolkit.from_config(
        GoogleSearchToolkitConfig(
            source="google-01",
            namespace="gsearch",
            title="Google Agent",
        )
    )
    tools, skills = await assemble_toolkits(
        [tk],
        runtime=ToolkitRuntime(
            drivers=manager.drivers,
            execution_context={"manager": manager},
        ),
    )

    session = EphemeralSessionMemory.from_config(
        config=MemoryConfig(),
        agent_id="google-harness-sdk-test",
        workflow_id="default",
        rules=Rules(),
    )
    session.init("google-harness-sdk-session")
    memory = session.start_question("What is Nuclia?")

    harness = AgentHarness(
        model="chatgpt-azure-5.6-terra",
        model_client=_ScriptedSearchLoopModel(),
        tools=tools,
        skills=skills,
        conversation_id="google-harness-sdk-session",
        execution_context={
            "manager": manager,
            "drivers": manager.drivers,
            "memory": memory,
        },
    )
    bridge = HarnessEventBridge(harness, memory)
    async with harness:
        async for ev in harness.run("What is Nuclia?"):
            await bridge.handle_event(ev)
    await bridge.finalize()

    assert len(memory.contexts) == 1
    ctx = memory.contexts[0]
    all_text = " ".join(chunk.text for chunk in ctx.chunks).lower()
    assert "rag" in all_text or "ai" in all_text or "nuclia" in ctx.summary.lower()
    assert any(chunk.origin_url for chunk in ctx.chunks)

    google_steps = [s for s in memory.steps if s.module == "google"]
    assert len(google_steps) == 1
    assert google_steps[0].external_usage is not None
    step_ext = google_steps[0].external_usage[0]
    assert step_ext.operation == ExternalUsageOperation.INTERNET_SEARCH
    assert step_ext.provider == "google"
    assert step_ext.model == "gemini-3.6-flash"
    assert step_ext.input_tokens == 28
    assert step_ext.output_tokens == 1190
    assert step_ext.requests == 1

    assert harness.usage.input_tokens == pytest.approx(460.0)
    assert harness.usage.output_tokens == pytest.approx(65.0)
    assert harness.usage.nuclia_input_tokens == pytest.approx(0.46)
    assert harness.usage.nuclia_output_tokens == pytest.approx(0.065)
    assert harness.usage.aggregated_external_usage() == [step_ext]
    assert memory.usage is not None
    assert memory.usage["external_usage"] == [step_ext.model_dump(mode="json")]


@pytest.mark.asyncio
@pytest.mark.vcr(
    ignore_localhost=True,
    match_on=["scheme", "host", "port", "path"],
)
async def test_google_harness_agent_e2e(monkeypatch: pytest.MonkeyPatch):
    """Evaluate HarnessAgentConfig + GoogleSearchToolkit end-to-end with NUA."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "dummy-project")
    load_entry_point_plugins()
    load_all_configurations("hyperforge_google")

    config = HarnessAgentConfig(
        execution_mode="loop",
        model=llm_defaults.smart,
        system_prompt=(
            "You are a research assistant. Always call the Google web search tool "
            "to gather grounded external facts before answering."
        ),
        drivers=[
            GoogleDriverConfig(
                identifier="google-01",
                name="google",
                provider="google",
                config=GoogleInnerConfig(
                    vertexai=True,
                    credentials=VERTEX_CREDENTIALS,
                ),
            )
        ],
        toolkits=[
            GoogleSearchToolkitConfig(
                source="google-01",
                namespace="gsearch",
                title="Google Search",
            )
        ],
    )

    state = await get_state(
        agent_id="google-e2e-agent",
        config=config,
        external_nua_api_key=NUA_KEY,
    )
    try:
        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="google-e2e-agent",
            workflow_id="default",
            rules=Rules(),
        )
        session.init("google-e2e-session")
        memory = session.start_question("What is Nuclia?")
        await state.agent(memory, state.manager)
    finally:
        await state.manager.aclose()

    assert len(memory.contexts) >= 1
    assert memory.final_answer is not None
    assert "nuclia" in memory.final_answer.lower()
    assert memory.usage is not None
    assert memory.usage["input_tokens"] > 0
    assert memory.usage["nuclia_input_tokens"] > 0
    ext = memory.usage["external_usage"]
    assert len(ext) == 1
    assert ext[0]["provider"] == "google"
    assert ext[0]["operation"] == "internet_search"
    assert ext[0]["input_tokens"] == 28
    assert ext[0]["output_tokens"] == 1190
    assert ext[0]["requests"] >= 1
