"""Tests for PerplexityToolkit evaluated with AgentHarness SDK and HarnessEventBridge."""

from __future__ import annotations

import os
from base64 import b64decode
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from hyperforge.configure import get_driver_config_instance, load_all_configurations
from hyperforge.harness import HarnessEventBridge
from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessMessage,
    HarnessTool,
    HarnessToolCall,
    ModelClient,
    ModelDelta,
    ToolCallContext,
    ToolkitRuntime,
    assemble_toolkits,
)
from hyperforge.manager import Manager
from hyperforge.memory import Context
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import ExternalUsageOperation, MemoryConfig, Rules
from nuclia.lib.nua import AsyncNuaClient
from perplexity.types.shared.chat_message_output import ChatMessageOutput

from hyperforge_perplexity import PerplexityToolkit, PerplexityToolkitConfig

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")

PERPLEXITY_KEY = os.environ.get("PERPLEXITY_API_KEY", "DUMMY_PERPLEXITY_KEY")

DRIVERS = [
    {
        "provider": "perplexity",
        "identifier": "perplexity-01",
        "name": "perplexity",
        "config": {"key": PERPLEXITY_KEY},
    },
]


class _ScriptedPerplexityLoopModel(ModelClient):
    """Deterministic ModelClient driving AgentHarness through a Perplexity tool turn."""

    def __init__(self, question: str) -> None:
        self._question = question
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
                        id="call-pplx-1",
                        name="pplx__perplexity_answer",
                        arguments={"question": self._question},
                    )
                ],
                input_tokens=100,
                output_tokens=20,
                nuclia_input_tokens=0.1,
                nuclia_output_tokens=0.02,
                model_input_tokens=100,
                model_output_tokens=20,
            )
        else:
            yield ModelDelta(
                text="Nuclia is Progress Software's Agentic RAG-as-a-Service platform.",
                input_tokens=250,
                output_tokens=30,
                nuclia_input_tokens=0.25,
                nuclia_output_tokens=0.03,
                model_input_tokens=250,
                model_output_tokens=30,
            )


async def _run_question(
    drivers: list[dict[str, Any]],
    question: str,
    config_overrides: dict[str, Any] | None = None,
) -> tuple[list[Context], Any, AgentHarness]:
    """Build Manager + PerplexityToolkit, run AgentHarness with HarnessEventBridge, return contexts & memory."""
    load_all_configurations("hyperforge_perplexity")
    nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
    manager = await Manager.from_config(
        drivers=[get_driver_config_instance(d) for d in drivers],
        nua=nua,
    )
    tk = await PerplexityToolkit.from_config(
        PerplexityToolkitConfig.model_validate(
            {
                "title": "Perplexity Agent",
                "source": "perplexity-01",
                "namespace": "pplx",
                **(config_overrides or {}),
            }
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
        agent_id="test",
        workflow_id="test",
        rules=Rules(),
    )
    session.init("test-session")
    memory = session.start_question(question)

    harness = AgentHarness(
        model="chatgpt-azure-5.6-terra",
        model_client=_ScriptedPerplexityLoopModel(question),
        tools=tools,
        skills=skills,
        conversation_id="test-session",
        execution_context={
            "manager": manager,
            "drivers": manager.drivers,
            "memory": memory,
        },
    )
    bridge = HarnessEventBridge(harness, memory)
    try:
        async with harness:
            async for ev in harness.run(question):
                await bridge.handle_event(ev)
        await bridge.finalize()
    finally:
        await manager.aclose()

    return memory.contexts, memory, harness


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_perplexity():
    contexts, memory, harness = await _run_question(
        DRIVERS,
        "What is Nuclia?",
        config_overrides={"domain": ["nuclia.com"], "related_questions": True},
    )
    assert len(contexts) == 1
    ctx = contexts[0]
    assert len(ctx.chunks) == 1
    assert "nuclia" in ctx.summary.lower()
    assert (
        ctx.chunks[0].origin_url
        == "https://nuclia.com/developers/architecture-of-nucliadb/"
    )
    assert len(ctx.chunks[0].url) >= 1
    assert len(memory.future_questions) == 5

    pplx_steps = [s for s in memory.steps if s.module == "perplexity"]
    assert len(pplx_steps) == 1
    usage = pplx_steps[0].external_usage
    assert usage is not None and len(usage) == 1
    event = usage[0]
    assert event.operation == ExternalUsageOperation.INTERNET_SEARCH
    assert event.provider == "perplexity"
    assert event.model == "sonar-pro"
    assert event.input_tokens == 11
    assert event.output_tokens == 460
    assert event.requests == 1

    assert harness.usage.aggregated_external_usage() == [event]
    assert memory.usage is not None
    assert memory.usage["external_usage"] == [event.model_dump(mode="json")]


@pytest.mark.asyncio
async def test_perplexity_search_images_skills_and_missing_driver(mocker):
    tk = await PerplexityToolkit.from_config(
        PerplexityToolkitConfig(
            source="pplx-mock",
            namespace="web",
            title="Perplexity Web",
            images=True,
            max_results=3,
        )
    )
    tools, skills = await assemble_toolkits([tk], ToolkitRuntime())
    assert [s.name for s in skills] == ["web-perplexity-search-guide"]
    assert skills[0].allowed_tools == (
        "web__perplexity_search",
        "web__perplexity_answer",
    )

    tool_map = {t.name: t for t in tools}

    # Missing driver raises ValueError
    empty_harness = SimpleNamespace(
        execution_context={"manager": Manager()},
        emit=AsyncMock(),
    )
    with pytest.raises(ValueError, match="not configured"):
        await tool_map["web__perplexity_search"].execute(
            ToolCallContext(
                harness=empty_harness,  # type: ignore[arg-type]
                name="web__perplexity_search",
                id="c-missing",
            ),
            {"question": "test"},
        )

    # Mock Perplexity driver for raw search + image answer
    fake_driver = MagicMock()
    fake_driver.client.search.create = AsyncMock(
        return_value=SimpleNamespace(
            results=[
                SimpleNamespace(
                    title="Nuclia Docs",
                    url="https://docs.nuclia.dev/rag",
                    snippet="Hybrid RAG engine documentation.",
                )
            ]
        )
    )
    fake_driver.client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=ChatMessageOutput(
                        role="assistant", content="Visual summary"
                    )
                )
            ],
            citations=["https://docs.nuclia.dev/rag"],
            images=[
                {
                    "image_url": "https://cdn.example.com/pic.png",
                    "origin_url": "https://example.com/page",
                }
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=34),
        )
    )

    img_http = AsyncMock()
    img_http.get = AsyncMock(
        return_value=httpx.Response(
            200,
            content=b"PNGDATA",
            headers={"Content-Type": "image/png; charset=binary"},
        )
    )
    img_cm = AsyncMock()
    img_cm.__aenter__.return_value = img_http
    img_cm.__aexit__.return_value = None
    mocker.patch("hyperforge_perplexity.toolkit.safe_http_client", return_value=img_cm)

    mgr = Manager()
    mgr.drivers["pplx-mock"] = fake_driver
    fake_harness = SimpleNamespace(
        execution_context={"manager": mgr},
        emit=AsyncMock(),
    )

    search_out = await tool_map["web__perplexity_search"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="web__perplexity_search",
            id="c-search",
        ),
        {"question": "Nuclia"},
    )
    assert len(search_out.contexts) == 1
    s_ctx = Context.model_validate(search_out.contexts[0])
    assert len(s_ctx.chunks) == 1
    assert s_ctx.chunks[0].title == "Nuclia Docs"
    assert s_ctx.chunks[0].origin_url == "https://docs.nuclia.dev/rag"
    assert s_ctx.chunks[0].text == "Hybrid RAG engine documentation."

    ans_out = await tool_map["web__perplexity_answer"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="web__perplexity_answer",
            id="c-ans",
        ),
        {"question": "Show diagram"},
    )
    a_ctx = Context.model_validate(ans_out.contexts[0])
    assert a_ctx.summary == "Visual summary"
    assert "https://example.com/page" in a_ctx.images
    img = a_ctx.images["https://example.com/page"]
    assert img.content_type == "image/png"
    assert b64decode(img.b64encoded) == b"PNGDATA"


@pytest.mark.skipif(
    os.environ.get("LOCAL_TESTING") is None,
    reason="Only run when LOCAL_TESTING env var is set.",
)
@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_perplexity_images():
    contexts, _, _ = await _run_question(
        DRIVERS,
        "What colors are 'duppi' usually?",
        config_overrides={"images": True, "related_questions": True},
    )
    assert len(contexts) > 0
    assert any(ctx.chunks for ctx in contexts)
    assert any(ctx.images for ctx in contexts)
