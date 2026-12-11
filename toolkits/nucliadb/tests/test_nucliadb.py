"""Tests for NucliaDBToolkit evaluated with AgentHarness SDK and HarnessEventBridge."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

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
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import Context, MemoryConfig, Rules
from hyperforge.utils.http import PrivateUrlError
from nuclia.lib.nua import AsyncNuaClient
from nucliadb_models import filters as ndb_filters

from hyperforge_nucliadb import (
    NucliaDBConnection,
    NucliaDBDriver,
    NucliaDBToolkit,
    NucliaDBToolkitConfig,
)
from hyperforge_nucliadb.toolkit import _merge_field_filters, _resolve_ndb_drivers

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")
KB_DF8B4C24_2807_4888_AD6C_AE97357A638B = os.environ.get(
    "KB_DF8B4C24_2807_4888_AD6C_AE97357A638B"
) or cassette_nua_key("https://europe-1.nuclia.cloud/")

DRIVERS_DOCS = [
    {
        "name": "nuclia-docs",
        "provider": "nucliadb",
        "identifier": "nuclia-docs",
        "config": {
            "url": "https://europe-1.nuclia.cloud/api",
            "manager": "https://europe-1.nuclia.cloud/api",
            "kbid": "df8b4c24-2807-4888-ad6c-ae97357a638b",
            "key": KB_DF8B4C24_2807_4888_AD6C_AE97357A638B,
            "filters": [],
            "description": "Documentation of the Nuclia API, recipes, reference",
        },
    },
]

DRIVERS_LOCAL = [
    {
        "name": "nuclia-docs",
        "provider": "nucliadb",
        "identifier": "nuclia-docs",
        "config": {
            "url": "http://localhost:8080/api",
            "manager": "http://localhost:8080/api",
            "kbid": "df8b4c24-2807-4888-ad6c-ae97357a638b",
            "key": KB_DF8B4C24_2807_4888_AD6C_AE97357A638B,
            "filters": [],
            "description": "Local NucliaDB endpoint",
        },
    }
]


class _ScriptedNucliaLoopModel(ModelClient):
    """Deterministic ModelClient driving AgentHarness through NucliaDB tool calls."""

    def __init__(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        final_text: str,
    ) -> None:
        self._calls = calls
        self._final_text = final_text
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
                    HarnessToolCall(id=f"call-ndb-{idx}", name=name, arguments=args)
                    for idx, (name, args) in enumerate(self._calls, start=1)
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
                text=self._final_text,
                input_tokens=200,
                output_tokens=30,
                nuclia_input_tokens=0.2,
                nuclia_output_tokens=0.03,
                model_input_tokens=200,
                model_output_tokens=30,
            )


async def _run_nucliadb_harness(
    drivers: list[dict[str, Any]],
    question: str,
    tool_calls: list[tuple[str, dict[str, Any]]],
    final_text: str,
) -> tuple[list[Context], Any, AgentHarness]:
    load_all_configurations("hyperforge_nucliadb")
    nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
    manager = await Manager.from_config(
        drivers=[get_driver_config_instance(d) for d in drivers],
        nua=nua,
    )
    tk = await NucliaDBToolkit.from_config(
        NucliaDBToolkitConfig(
            sources=["nuclia-docs"],
            namespace="ndb",
            title="Nuclia Docs",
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
        agent_id="default",
        workflow_id="default",
        rules=Rules(),
    )
    session.init("test-session")
    memory = session.start_question(question)

    harness = AgentHarness(
        model="chatgpt-azure-4o-mini",
        model_client=_ScriptedNucliaLoopModel(tool_calls, final_text),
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


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_nucliadb_agent_basic_ask():
    question = "Como usar max_tokens.answer. En español y dame link a la doucmentación"
    contexts, memory, _ = await _run_nucliadb_harness(
        DRIVERS_DOCS,
        question,
        tool_calls=[
            ("ndb__list_labels", {}),
            ("ndb__ask", {"question": question}),
        ],
        final_text="Usa el parámetro `max_tokens` en `/ask` para limitar el contexto y la respuesta.",
    )
    assert memory.final_answer and "max_tokens" in memory.final_answer
    assert len(contexts) == 1
    ctx = contexts[0]
    assert ctx.summary and "max_tokens" in ctx.summary
    assert len(ctx.chunks) > 0
    assert all(chunk.source == "nuclia-docs" for chunk in ctx.chunks)


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_nucliadb_agent_simple():
    question = "Como usar max_tokens.answer. En español y dame link a la doucmentación"
    _, memory, _ = await _run_nucliadb_harness(
        DRIVERS_DOCS,
        question,
        tool_calls=[
            ("ndb__list_labels", {}),
            ("ndb__find", {"query": "max_tokens"}),
        ],
        final_text="El parámetro `max_tokens` controla el límite de tokens.",
    )
    assert memory.final_answer and "max_tokens" in memory.final_answer
    tool_steps = [s for s in memory.steps if s.module == "harness_tool"]
    assert len(tool_steps) == 2
    assert {s.title for s in tool_steps} == {
        "Tool: ndb__list_labels",
        "Tool: ndb__find",
    }


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_nucliadb_agent_simple_disable_ai_parameter_search():
    question = "Como usar max_tokens.answer. En español y dame link a la doucmentación"
    _, memory, _ = await _run_nucliadb_harness(
        DRIVERS_DOCS,
        question,
        tool_calls=[
            ("ndb__find", {"query": "max_tokens", "keyword_filters": ["max_tokens"]}),
        ],
        final_text="Documentación de `max_tokens` recuperada.",
    )
    assert memory.final_answer and "max_tokens" in memory.final_answer


def test_merge_field_filters_combines_driver_and_query_filters():
    conn = NucliaDBConnection(
        url="https://europe-1.nuclia.cloud/api",
        manager="https://europe-1.nuclia.cloud/api",
        kbid="df8b4c24-2807-4888-ad6c-ae97357a638b",
        description="docs",
        filters=["/l/foo/bar", "/e/CITY/NewYork", "/n/i/application/pdf"],
        filter_expression=ndb_filters.FilterExpression(
            field=ndb_filters.FieldMimetype(type="application", subtype="pdf")
        ),
    )
    driver = NucliaDBDriver.model_construct(
        provider="nucliadb",
        name="docs",
        config=conn,
        driver=SimpleNamespace(),
        manager=SimpleNamespace(),
        _synonyms=None,
    )

    rid_uuid = "9f7036a7-a669-4700-b72d-52eb58a8326c"
    merged = _merge_field_filters(
        driver,
        keyword_filters=["max_tokens", "ask"],
        resource_filters=[rid_uuid],
    )
    assert merged is not None
    assert isinstance(merged.field, ndb_filters.And)
    assert len(merged.field.operands) == 2
    assert merged.field.operands[1] == ndb_filters.FieldMimetype(
        type="application", subtype="pdf"
    )
    query_and = merged.field.operands[0]
    assert isinstance(query_and, ndb_filters.And)
    assert len(query_and.operands) == 3
    assert query_and.operands[1] == ndb_filters.Or(
        operands=[ndb_filters.Resource(id=rid_uuid)]
    )
    driver_filters = query_and.operands[2]
    assert isinstance(driver_filters, ndb_filters.And)
    assert driver_filters.operands == [
        ndb_filters.Label(labelset="foo", label="bar"),
        ndb_filters.Entity(subtype="CITY", value="NewYork"),
        ndb_filters.FieldMimetype(type="application", subtype="pdf"),
    ]


def test_resolve_ndb_drivers_autodiscovers_and_validates():
    ndb_drv = SimpleNamespace(provider="nucliadb")
    sync_drv = SimpleNamespace(provider="sync")
    other_drv = SimpleNamespace(provider="http")

    resolved = _resolve_ndb_drivers(
        {"kb1": ndb_drv, "sync1": sync_drv, "web": other_drv},
        sources=[],
    )
    assert [src_id for src_id, _ in resolved] == ["kb1", "sync1"]

    with pytest.raises(ValueError, match="not configured"):
        _resolve_ndb_drivers({"kb1": ndb_drv}, sources=["missing-kb"])

    with pytest.raises(ValueError, match="No NucliaDB driver configured"):
        _resolve_ndb_drivers({"web": other_drv}, sources=[])


@pytest.mark.asyncio
async def test_toolkit_tools_advanced_ask_catalog_title_images_and_skills():
    tk = await NucliaDBToolkit.from_config(
        NucliaDBToolkitConfig(sources=["kb"], namespace="ndb", title="KB")
    )
    tools, skills = await assemble_toolkits([tk], ToolkitRuntime())
    assert [s.name for s in skills] == ["ndb-nucliadb-search-guide"]
    assert skills[0].allowed_tools == (
        "ndb__ask",
        "ndb__ask_by_title",
        "ndb__list_labels",
        "ndb__catalog_search",
    )
    tool_map = {t.name: t for t in tools}

    rid_1 = "9f7036a7a6694700b72d52eb58a8326c"
    client = AsyncMock()
    client.catalog.return_value = SimpleNamespace(
        resources={
            rid_1: SimpleNamespace(title="Architecture Guide", icon="application/pdf")
        }
    )
    client.ask.return_value = SimpleNamespace(
        answer="Architecture answer.",
        status="success",
        citation_footnote_to_context={},
        citations={},
        retrieval_results=SimpleNamespace(
            best_matches=[f"{rid_1}/f/doc/0-50"],
            resources={
                rid_1: SimpleNamespace(
                    title="Architecture Guide",
                    origin=SimpleNamespace(url="https://docs.example.com/arch.pdf"),
                    fields={
                        "/f/doc": SimpleNamespace(
                            paragraphs={
                                f"{rid_1}/f/doc/0-50": SimpleNamespace(
                                    text="System architecture details."
                                )
                            }
                        )
                    },
                )
            },
        ),
    )
    client.get_resource_by_id.return_value = SimpleNamespace(
        data=SimpleNamespace(
            files={
                "file-1": SimpleNamespace(
                    extracted=SimpleNamespace(
                        file=SimpleNamespace(
                            nested_list_position=["img_p1.png", "img_p2.png"],
                            file_generated={
                                "img_p1.png": SimpleNamespace(
                                    uri=f"/kb/kb-uuid/resource/{rid_1}/file/file-1/download/extracted/generated/img_p1.png"
                                ),
                                "img_p2.png": SimpleNamespace(uri=""),
                            },
                        )
                    )
                )
            }
        )
    )

    fake_driver = NucliaDBDriver.model_construct(
        provider="nucliadb",
        name="kb",
        config=NucliaDBConnection(
            url="https://europe-1.nuclia.cloud/api",
            manager="https://europe-1.nuclia.cloud/api",
            kbid="kb-uuid",
            description="Test KB",
            catalog_filter_expression=ndb_filters.CatalogFilterExpression(
                resource=ndb_filters.ResourceMimetype(type="application", subtype="pdf")
            ),
        ),
        driver=client,
        manager=SimpleNamespace(),
        _synonyms=None,
    )

    mgr = Manager()
    mgr.drivers["kb"] = fake_driver
    fake_harness = SimpleNamespace(
        execution_context={"manager": mgr},
        emit=AsyncMock(),
    )

    # catalog_search
    cat_out = await tool_map["ndb__catalog_search"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__catalog_search",
            id="c-cat",
        ),
        {"query": "Architecture", "filters": ["/l/topic/arch"], "page_size": 10},
    )
    assert cat_out.resources_by_source == {
        "kb": [{"id": rid_1, "title": "Architecture Guide", "icon": "application/pdf"}]
    }

    # ask_by_title (combines search_by_title + full_resource ask)
    title_ask_out = await tool_map["ndb__ask_by_title"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__ask_by_title",
            id="c-title-ask",
        ),
        {"title": "Architecture Guide", "question": "Explain the architecture"},
    )
    assert len(title_ask_out.contexts) == 1
    t_ctx = Context.model_validate(title_ask_out.contexts[0])
    assert t_ctx.summary == "Architecture answer."
    assert t_ctx.chunks[0].origin_url == "https://docs.example.com/arch.pdf"

    # advanced_ask
    adv_out = await tool_map["ndb__advanced_ask"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__advanced_ask",
            id="c-adv",
        ),
        {
            "question": "Details?",
            "top_k": 5,
            "min_score": 0.4,
            "resource_filters": [rid_1],
            "generate_answer": False,
        },
    )
    assert len(adv_out.contexts) == 1
    adv_req = client.ask.await_args.kwargs["content"]
    assert adv_req.top_k == 5
    assert adv_req.min_score == 0.4
    assert adv_req.generate_answer is False

    # get_images
    img_out = await tool_map["ndb__get_images"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__get_images",
            id="c-imgs",
        ),
        {"title": "Architecture Guide"},
    )
    assert len(img_out.contexts) == 1
    img_ctx = Context.model_validate(img_out.contexts[0])
    assert img_ctx.image_urls == [
        f"/kb/kb-uuid/resource/{rid_1}/file/file-1/download/extracted/generated/img_p1.png"
    ]


@pytest.mark.asyncio
async def test_nucliadb_not_localhost():
    load_all_configurations("hyperforge_nucliadb")
    nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
    manager = await Manager.from_config(
        drivers=[get_driver_config_instance(d) for d in DRIVERS_LOCAL],
        nua=nua,
    )
    tk = await NucliaDBToolkit.from_config(
        NucliaDBToolkitConfig(sources=["nuclia-docs"], namespace="ndb")
    )
    tools, _ = await assemble_toolkits([tk], ToolkitRuntime())
    tool_map = {t.name: t for t in tools}
    fake_harness = SimpleNamespace(
        execution_context={"manager": manager},
        emit=AsyncMock(),
    )

    try:
        with pytest.raises(PrivateUrlError):
            await tool_map["ndb__ask"].execute(
                ToolCallContext(
                    harness=fake_harness,  # type: ignore[arg-type]
                    name="ndb__ask",
                    id="c-ssrf",
                ),
                {"question": "Como usar max_tokens"},
            )
    finally:
        await manager.aclose()
