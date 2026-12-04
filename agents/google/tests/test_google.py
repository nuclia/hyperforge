import json
import os
from uuid import uuid4

import pytest
from hyperforge.configure import get_driver_config_instance, load_all_configurations
from hyperforge.manager import Manager
from hyperforge.memory import Context
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import ExternalUsageOperation, MemoryConfig, Rules
from nuclia.lib.nua import AsyncNuaClient

from hyperforge_google.agent import GoogleAgent
from hyperforge_google.config import GoogleAgentConfig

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

pytestmark = [
    pytest.mark.vcr(
        ignore_localhost=True,
        match_on=["scheme", "host", "port", "path"],
    ),
    pytest.mark.asyncio,
]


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


async def _run_question(
    drivers: list[dict],
    question: str,
) -> tuple[list[Context], EphemeralSessionMemory]:
    """Build a manager from driver configs, run the agent, return contexts."""
    load_all_configurations("hyperforge_google")
    # Google agent doesn't use nua — construct client directly with test values
    nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
    manager = await Manager.from_config(
        drivers=[get_driver_config_instance(d) for d in drivers],
        nua=nua,
    )
    config = GoogleAgentConfig.model_validate(
        {
            "module": "google",
            "title": "Google Agent",
            "source": "google-01",
        }
    )
    agent = GoogleAgent(config=config)
    await agent.inner_from_config(config)

    session = EphemeralSessionMemory.from_config(
        config=MemoryConfig(),
        agent_id="test",
        workflow_id="test",
        rules=Rules(),
    )
    session.init("test-session")
    memory = session.start_question(question)

    flow_id = uuid4().hex
    await agent.get_question_context(
        memory=memory,
        manager=manager,
        question_uuid=memory.original_question_uuid,
        question=question,
        flow_id=flow_id,
    )
    return memory.get_agent_contexts(flow_id=flow_id, agent_id=agent.agent_id), memory


async def test_google(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "dummy-project")
    contexts, memory = await _run_question(
        DRIVERS,
        "What is Nuclia?",
    )
    assert len(contexts) > 0
    all_text = " ".join(chunk.text for ctx in contexts for chunk in ctx.chunks).lower()
    summary = " ".join(ctx.summary for ctx in contexts if ctx.summary).lower()
    assert "rag" in all_text or "ai" in all_text or "rag" in summary or "ai" in summary
    usage = next(step.external_usage for step in memory.steps if step.external_usage)
    assert len(usage) == 1
    event = usage[0]
    assert event.operation == ExternalUsageOperation.INTERNET_SEARCH
    assert event.provider == "google"
    assert event.model == "gemini-3.6-flash"
    assert event.input_tokens > 0
    assert event.output_tokens > 0
    assert event.requests == 1


@pytest.mark.vcr(
    cassette_library_dir="tests/cassettes/test_google",
    path_transformer=lambda _: "test_google.yaml",
    ignore_localhost=True,
    match_on=["scheme", "host", "port", "path"],
)
async def test_google_toolkit_reports_and_aggregates_consumption_on_harness(
    monkeypatch: pytest.MonkeyPatch,
):
    """Validate GoogleSearchToolkit inside HarnessAgent aggregates loop LLM + Google external tokens."""
    from collections.abc import AsyncIterator
    from typing import Any

    from hyperforge.harness import HarnessAgent, HarnessAgentConfig, HarnessEventBridge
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

    from hyperforge_google.toolkit import GoogleSearchToolkit, GoogleSearchToolkitConfig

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

    class _LoopModelClient(ModelClient):
        def __init__(self) -> None:
            self._turn = 0

        async def stream(
            self,
            *,
            model: str,
            reasoning_effort: str,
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
                    text="Nuclia is Progress Software's Agentic RAG platform.",
                    input_tokens=340,
                    output_tokens=40,
                    nuclia_input_tokens=0.34,
                    nuclia_output_tokens=0.04,
                    model_input_tokens=340,
                    model_output_tokens=40,
                )

    session = EphemeralSessionMemory.from_config(
        config=MemoryConfig(),
        agent_id="google-harness-test",
        workflow_id="default",
        rules=Rules(),
    )
    session.init("google-harness-session")
    memory = session.start_question("What is Nuclia?")

    harness = AgentHarness(
        model="chatgpt-azure-5.6-terra",
        model_client=_LoopModelClient(),
        tools=tools,
        skills=skills,
        conversation_id="google-harness-session",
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

    # 1. Context retrieved from GoogleSearchToolkit
    assert len(memory.contexts) == 1
    assert "nuclia" in memory.contexts[0].summary.lower()

    # 2. Step-level ExternalUsage matches GoogleAgent parity (28 input, 627+563=1190 output)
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

    # 3. Harness loop usage aggregates BOTH loop LLM tokens AND Google external consumption
    assert harness.usage.input_tokens == pytest.approx(460.0)
    assert harness.usage.output_tokens == pytest.approx(65.0)
    assert harness.usage.nuclia_input_tokens == pytest.approx(0.46)
    assert harness.usage.nuclia_output_tokens == pytest.approx(0.065)
    agg_ext = harness.usage.aggregated_external_usage()
    assert len(agg_ext) == 1
    assert agg_ext[0] == step_ext

    # 4. QuestionMemory.usage exposes the unified summary dictionary
    assert memory.usage is not None
    assert memory.usage["input_tokens"] == pytest.approx(460.0)
    assert memory.usage["nuclia_input_tokens"] == pytest.approx(0.46)
    assert memory.usage["external_usage"] == [
        {
            "operation": "internet_search",
            "provider": "google",
            "model": "gemini-3.6-flash",
            "input_tokens": 28,
            "output_tokens": 1190,
            "image": 0,
            "requests": 1,
        }
    ]
    cfg = HarnessAgentConfig(
        model="chatgpt-azure-5.6-terra",
        toolkits=[tk.config],
    )
    assert cfg.toolkits[0].toolkit == "google"
    assert isinstance(HarnessAgent(cfg, agents=[], toolkits=[tk]), HarnessAgent)
