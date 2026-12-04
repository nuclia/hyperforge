from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic import BaseModel

from hyperforge.harness import HarnessEventBridge
from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessEventType,
    HarnessMessage,
    HarnessTool,
    HarnessToolCall,
    HarnessUsage,
    InMemoryAuditStore,
    ModelClient,
    ModelDelta,
    ToolCallContext,
    UsageLimitExceeded,
    UsageLimits,
    aggregate_external_usage,
    codemode,
    tool,
)
from hyperforge.memory.memory import NoMemorySessionMemory
from hyperforge.models import (
    ExternalUsage,
    ExternalUsageOperation,
    MemoryConfig,
)
from hyperforge.server.cache import NoCache


class _ScriptedModelClient(ModelClient):
    def __init__(self, deltas_per_turn: list[list[ModelDelta]]) -> None:
        self._turns = list(deltas_per_turn)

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
        deltas = self._turns.pop(0) if self._turns else [ModelDelta(text="done")]
        for delta in deltas:
            yield delta


class _SearchQuery(BaseModel):
    question: str


class _SearchResult(BaseModel):
    answer: str


def test_harness_usage_aggregates_external_usage_by_provider_and_model() -> None:
    usage = HarnessUsage()
    usage.record_model_usage(
        nuclia_input_tokens=1.5,
        nuclia_output_tokens=0.5,
        model_input_tokens=150,
        model_output_tokens=50,
    )
    usage.record_external_usage(
        [
            ExternalUsage(
                operation=ExternalUsageOperation.INTERNET_SEARCH,
                provider="google",
                model="gemini-3.6-flash",
                input_tokens=28,
                output_tokens=1190,
                requests=1,
            ),
            ExternalUsage(
                operation=ExternalUsageOperation.INTERNET_SEARCH,
                provider="google",
                model="gemini-3.6-flash",
                input_tokens=32,
                output_tokens=810,
                requests=1,
            ),
            ExternalUsage(
                operation=ExternalUsageOperation.INTERNET_SEARCH,
                provider="perplexity",
                model="sonar-pro",
                input_tokens=40,
                output_tokens=120,
                requests=1,
            ),
        ]
    )

    assert usage.input_tokens == 150
    assert usage.output_tokens == 50
    assert usage.nuclia_input_tokens == 1.5
    assert usage.nuclia_output_tokens == 0.5

    merged = usage.aggregated_external_usage()
    assert len(merged) == 2
    assert merged[0] == ExternalUsage(
        operation=ExternalUsageOperation.INTERNET_SEARCH,
        provider="google",
        model="gemini-3.6-flash",
        input_tokens=60,
        output_tokens=2000,
        requests=2,
    )
    assert merged[1] == ExternalUsage(
        operation=ExternalUsageOperation.INTERNET_SEARCH,
        provider="perplexity",
        model="sonar-pro",
        input_tokens=40,
        output_tokens=120,
        requests=1,
    )
    dumped = usage.to_dict()
    assert dumped["external_usage"][0]["requests"] == 2
    assert dumped["external_usage"][0]["input_tokens"] == 60
    assert dumped["external_usage"][0]["output_tokens"] == 2000
    assert aggregate_external_usage(dumped["external_usage"]) == merged


@pytest.mark.asyncio
async def test_loop_aggregates_model_toolkit_and_google_external_usage() -> None:
    @tool(name="google__internet_search", description="Search Google")
    async def google_search(ctx: ToolCallContext, value: _SearchQuery) -> _SearchResult:
        ctx.record_usage(
            external_usage=[
                ExternalUsage(
                    operation=ExternalUsageOperation.INTERNET_SEARCH,
                    provider="google",
                    model="gemini-3.6-flash",
                    input_tokens=30,
                    output_tokens=400,
                    requests=1,
                )
            ]
        )
        return _SearchResult(answer=f"Web result for {value.question}")

    @tool(name="rephrase__rephrase_query", description="Rephrase query via NUA")
    async def rephrase_query(
        ctx: ToolCallContext, value: _SearchQuery
    ) -> _SearchResult:
        ctx.record_usage(
            nuclia_input_tokens=0.25,
            nuclia_output_tokens=0.05,
            model_input_tokens=250,
            model_output_tokens=50,
        )
        return _SearchResult(answer=f"Focused: {value.question}")

    client = _ScriptedModelClient(
        [
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="c1",
                            name="rephrase__rephrase_query",
                            arguments={"question": "Nuclia pricing"},
                        ),
                        HarnessToolCall(
                            id="c2",
                            name="google__internet_search",
                            arguments={"question": "Nuclia pricing"},
                        ),
                    ],
                    input_tokens=100,
                    output_tokens=20,
                    nuclia_input_tokens=0.10,
                    nuclia_output_tokens=0.02,
                    model_input_tokens=100,
                    model_output_tokens=20,
                )
            ],
            [
                ModelDelta(
                    tool_calls=[
                        HarnessToolCall(
                            id="c3",
                            name="google__internet_search",
                            arguments={"question": "Progress Nuclia acquisition"},
                        )
                    ],
                    input_tokens=140,
                    output_tokens=15,
                    nuclia_input_tokens=0.14,
                    nuclia_output_tokens=0.015,
                    model_input_tokens=140,
                    model_output_tokens=15,
                )
            ],
            [
                ModelDelta(
                    text="Nuclia is part of Progress Software.",
                    input_tokens=180,
                    output_tokens=30,
                    nuclia_input_tokens=0.18,
                    nuclia_output_tokens=0.03,
                    model_input_tokens=180,
                    model_output_tokens=30,
                )
            ],
        ]
    )

    audit_store = InMemoryAuditStore()
    session = NoMemorySessionMemory(MemoryConfig(), "agent-1", "wf-1", cache=NoCache())
    session.init("conv-usage")
    memory = session.start_question("Tell me about Nuclia")

    harness = AgentHarness(
        model="test-model",
        model_client=client,
        tools=[rephrase_query, google_search],
        conversation_id="conv-usage",
        audit_sink=audit_store,
    )
    bridge = HarnessEventBridge(harness, memory)
    events = []
    async with harness:
        async for ev in harness.run("Tell me about Nuclia"):
            events.append(ev)
            await bridge.handle_event(ev)
    await bridge.finalize()

    # Loop LLM (100+140+180=420) + rephrase toolkit (250) = 670 model input tokens
    assert harness.usage.input_tokens == pytest.approx(670.0)
    # Loop LLM (20+15+30=65) + rephrase toolkit (50) = 115 model output tokens
    assert harness.usage.output_tokens == pytest.approx(115.0)
    # Nuclia input: 0.10 + 0.14 + 0.18 + 0.25 = 0.67
    assert harness.usage.nuclia_input_tokens == pytest.approx(0.67)
    # Nuclia output: 0.02 + 0.015 + 0.03 + 0.05 = 0.115
    assert harness.usage.nuclia_output_tokens == pytest.approx(0.115)

    # Google external usage aggregated across the 2 tool calls
    agg_ext = harness.usage.aggregated_external_usage()
    assert len(agg_ext) == 1
    assert agg_ext[0] == ExternalUsage(
        operation=ExternalUsageOperation.INTERNET_SEARCH,
        provider="google",
        model="gemini-3.6-flash",
        input_tokens=60,
        output_tokens=800,
        requests=2,
    )

    # TURN_COMPLETED & QuestionMemory.usage report the full aggregated summary
    turn_completed = next(
        e for e in events if e.type == HarnessEventType.TURN_COMPLETED
    )
    assert turn_completed.payload["usage"]["input_tokens"] == pytest.approx(670.0)
    assert turn_completed.payload["usage"]["external_usage"] == [
        {
            "operation": "internet_search",
            "provider": "google",
            "model": "gemini-3.6-flash",
            "input_tokens": 60,
            "output_tokens": 800,
            "image": 0,
            "requests": 2,
        }
    ]
    assert memory.usage == turn_completed.payload["usage"]

    # Individual steps on QuestionMemory preserve per-step external_usage & nuclia tokens
    ext_steps = [s for s in memory.steps if s.external_usage]
    assert len(ext_steps) == 2
    assert all(
        s.external_usage[0].provider == "google" for s in ext_steps if s.external_usage
    )
    rephrase_step = next(
        s for s in memory.steps if "rephrase__rephrase_query" in s.title
    )
    assert rephrase_step.input_nuclia_tokens == pytest.approx(0.25)
    assert rephrase_step.output_nuclia_tokens == pytest.approx(0.05)

    # Audit episode includes both model + toolkit + external token totals (670 + 60 = 730)
    assert harness.last_audit_episode_id is not None
    traj = await audit_store.get_episode(harness.last_audit_episode_id)
    assert traj is not None
    assert traj.episode.input_tokens == pytest.approx(730.0)
    assert traj.episode.output_tokens == pytest.approx(915.0)


@pytest.mark.asyncio
async def test_code_workflow_and_subagent_aggregate_toolkit_consumption() -> None:
    @tool(name="google__internet_search", description="Search Google")
    async def google_search(ctx: ToolCallContext, value: _SearchQuery) -> _SearchResult:
        ctx.record_usage(
            external_usage=[
                ExternalUsage(
                    operation=ExternalUsageOperation.INTERNET_SEARCH,
                    provider="google",
                    model="gemini-3.6-flash",
                    input_tokens=25,
                    output_tokens=300,
                    requests=1,
                )
            ]
        )
        return _SearchResult(answer=f"Grounded: {value.question}")

    @tool(name="synth__summarize", description="Summarize via NUA")
    async def summarize(ctx: ToolCallContext, value: _SearchQuery) -> _SearchResult:
        ctx.record_usage(
            nuclia_input_tokens=0.4,
            nuclia_output_tokens=0.1,
            model_input_tokens=400,
            model_output_tokens=100,
        )
        return _SearchResult(answer=f"Summary: {value.question}")

    session = NoMemorySessionMemory(
        MemoryConfig(), "agent-code", "wf-code", cache=NoCache()
    )
    session.init("conv-code")
    memory = session.start_question("Compare cloud regions")

    harness = AgentHarness(
        model="code-workflow",
        model_client=_ScriptedModelClient([]),
        tools=[google_search, summarize, codemode],
        conversation_id="conv-code",
    )
    bridge = HarnessEventBridge(harness, memory)
    code = (
        "r1 = google__internet_search(question=question)\n"
        "r2 = google__internet_search(question=question + ' pricing')\n"
        "s = synth__summarize(question=r1['answer'] + ' ' + r2['answer'])\n"
        "output({'answer': s['answer']})\n"
    )
    async with harness:
        async for ev in harness.run_code_workflow(code, "Compare cloud regions"):
            await bridge.handle_event(ev)
    await bridge.finalize()

    assert harness.usage.nuclia_input_tokens == pytest.approx(0.4)
    assert harness.usage.nuclia_output_tokens == pytest.approx(0.1)
    assert harness.usage.input_tokens == pytest.approx(400.0)
    assert harness.usage.output_tokens == pytest.approx(100.0)
    agg = harness.usage.aggregated_external_usage()
    assert len(agg) == 1
    assert agg[0].requests == 2
    assert agg[0].input_tokens == 50
    assert agg[0].output_tokens == 600
    assert memory.usage is not None
    assert memory.usage["external_usage"][0]["requests"] == 2
    assert len([s for s in memory.steps if s.external_usage]) == 2


@pytest.mark.asyncio
async def test_toolkit_model_usage_enforces_token_limits() -> None:
    @tool(name="heavy_llm_tool", description="Consumes many tokens")
    async def heavy_llm_tool(
        ctx: ToolCallContext, value: _SearchQuery
    ) -> _SearchResult:
        ctx.record_usage(model_input_tokens=500, model_output_tokens=50)
        return _SearchResult(answer=value.question)

    harness = AgentHarness(
        model="test-model",
        model_client=_ScriptedModelClient(
            [
                [
                    ModelDelta(
                        tool_calls=[
                            HarnessToolCall(
                                id="c1",
                                name="heavy_llm_tool",
                                arguments={"question": "hi"},
                            )
                        ],
                        input_tokens=100,
                        output_tokens=10,
                    )
                ],
                [ModelDelta(text="done", input_tokens=50, output_tokens=10)],
            ]
        ),
        tools=[heavy_llm_tool],
        usage_limits=UsageLimits(max_input_tokens=400),
    )

    with pytest.raises(UsageLimitExceeded, match="max_input_tokens"):
        async with harness:
            async for _ in harness.run("hi"):
                pass

    # Aborted immediately when the tool exceeded max_input_tokens (100 + 500 = 600),
    # without making a second LLM turn!
    assert harness.usage.turns == 1
    assert harness.usage.input_tokens == pytest.approx(600.0)
