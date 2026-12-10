from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hyperforge.harness_sdk import ToolCallContext, ToolkitRuntime, assemble_toolkits
from hyperforge.manager import Manager
from hyperforge.models import Context
from nucliadb_models import filters as ndb_filters

from hyperforge_nucliadb import (
    NucliaDBDriver,
    NucliaDBToolkit,
    NucliaDBToolkitConfig,
)


def _make_ndb_driver(client: AsyncMock) -> NucliaDBDriver:
    return NucliaDBDriver.model_construct(
        provider="nucliadb",
        name="kb",
        config=SimpleNamespace(
            kbid="test-kb",
            filters=[],
            filter_expression=None,
            catalog_filter_expression=None,
        ),
        driver=client,
        manager=SimpleNamespace(),
        _synonyms=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("labelsets", [None, [], ["topic"]])
async def test_driver_field_labels_handles_label_selection(labelsets):
    client = AsyncMock()
    client.catalog.return_value = SimpleNamespace(
        fulltext=SimpleNamespace(
            total=2,
            facets={
                "/classification.labels/topic": {
                    "/classification.labels/topic/science": 2,
                }
            },
        )
    )
    driver = _make_ndb_driver(client)

    labels, total = await driver.field_labels(labelsets=labelsets)

    assert total == 2
    assert labels == {"topic": {"science": 2}}
    expected_prefixes = (
        ["/classification.labels/topic"] if labelsets else ["/classification.labels"]
    )
    client.catalog.assert_awaited_once_with(
        kbid="test-kb",
        faceted=expected_prefixes,
        page_size=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("labelset_filter", ["", "topic"])
async def test_toolkit_list_labels_and_ask_label_filtering(labelset_filter):
    client = AsyncMock()
    client.get_labelsets.return_value = SimpleNamespace(
        labelsets={
            "topic": SimpleNamespace(
                labels=[
                    SimpleNamespace(title="science"),
                    SimpleNamespace(title="tech"),
                ]
            ),
            "doctype": SimpleNamespace(labels=[SimpleNamespace(title="report")]),
        }
    )
    client.ask = AsyncMock(
        return_value=SimpleNamespace(
            answer="There are 2 science documents.",
            status="success",
            citation_footnote_to_context={"1": "res1/t/body/0-20"},
            citations={},
            retrieval_results=SimpleNamespace(
                best_matches=[],
                resources={
                    "res1": SimpleNamespace(
                        title="Science Report",
                        origin=SimpleNamespace(url="https://example.com/report"),
                        fields={
                            "/t/body": SimpleNamespace(
                                paragraphs={
                                    "res1/t/body/0-20": SimpleNamespace(
                                        text="Science summary text."
                                    )
                                }
                            )
                        },
                    )
                },
            ),
        )
    )
    driver = _make_ndb_driver(client)

    mgr = Manager()
    mgr.drivers["kb"] = driver
    fake_harness = SimpleNamespace(
        execution_context={"manager": mgr},
        emit=AsyncMock(),
    )

    tk = await NucliaDBToolkit.from_config(
        NucliaDBToolkitConfig(sources=["kb"], namespace="ndb")
    )
    tools, _ = await assemble_toolkits([tk], ToolkitRuntime())
    tool_map = {t.name: t for t in tools}

    labels_out = await tool_map["ndb__list_labels"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__list_labels",
            id="call-labels",
        ),
        {"labelset": labelset_filter},
    )
    if labelset_filter:
        assert labels_out.labels_by_source == {"kb": {"topic": ["science", "tech"]}}
    else:
        assert labels_out.labels_by_source == {
            "kb": {"topic": ["science", "tech"], "doctype": ["report"]}
        }

    ask_out = await tool_map["ndb__ask"].execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="ndb__ask",
            id="call-ask",
        ),
        {
            "question": "How many science reports?",
            "labels": ["doctype/report", "topic/science", "topic/tech"],
        },
    )
    assert len(ask_out.contexts) == 1
    ctx = Context.model_validate(ask_out.contexts[0])
    assert ctx.summary == "There are 2 science documents."
    assert len(ctx.chunks) == 1
    assert ctx.chunks[0].source == "kb"
    assert ctx.chunks[0].title == "Science Report"
    assert ctx.chunks[0].text == "Science summary text."

    ask_req = client.ask.await_args.kwargs["content"]
    assert ask_req.filter_expression is not None
    assert isinstance(ask_req.filter_expression.field, ndb_filters.And)
    # Single label in `doctype` -> Label; two labels in `topic` -> Or(...)
    assert ndb_filters.Label(labelset="doctype", label="report") in (
        ask_req.filter_expression.field.operands
    )
    assert any(
        isinstance(op, ndb_filters.Or) and len(op.operands) == 2
        for op in ask_req.filter_expression.field.operands
    )
