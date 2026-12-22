from nucliadb_models.resource import KnowledgeBoxObj
from nucliadb_sdk.v2 import NucliaDBAsync

from hyperforge.harness_sdk import (
    HarnessConversation,
    HarnessEvent,
    HarnessEventType,
    NucliaDBHarnessStorage,
)
from hyperforge.models import Chunk, Context


async def test_nucliadb_harness_storage_save_load(
    sdk_async: NucliaDBAsync, arag_kb: KnowledgeBoxObj
):
    storage = NucliaDBHarnessStorage(sdk_async, arag_kb.uuid)

    assert await storage.get_conversation("sess-1") is None

    await storage.create_conversation(
        HarnessConversation(id="sess-1", title="Bread session")
    )
    await storage.append_event(
        HarnessEvent(
            id="ev-1",
            conversation_id="sess-1",
            turn_id="t1",
            type=HarnessEventType.TURN_STARTED,
            payload={"prompt": "How to make bread?"},
        )
    )
    await storage.append_event(
        HarnessEvent(
            id="ev-2",
            conversation_id="sess-1",
            turn_id="t1",
            type=HarnessEventType.TURN_COMPLETED,
            payload={"text": "With ingredients and love", "is_answered": True},
        )
    )

    reloaded = NucliaDBHarnessStorage(sdk_async, arag_kb.uuid)
    events = [ev async for ev in reloaded.iter_events("sess-1")]
    assert len(events) == 2
    assert events[0].payload["prompt"] == "How to make bread?"
    assert events[1].payload["text"] == "With ingredients and love"

    page1 = await reloaded.list_events("sess-1", limit=1)
    assert [ev.id for ev in page1.items] == ["ev-1"]
    assert page1.has_more is True
    assert page1.next_pointer == "ev-1"
    page2 = await reloaded.list_events("sess-1", limit=1, pointer=page1.next_pointer)
    assert [ev.id for ev in page2.items] == ["ev-2"]
    assert page2.has_more is False
    assert page2.next_pointer is None


def test_context_markdown_renders_chunks_and_summary():
    ctx = Context(
        summary="The answer is already known from an upstream tool.",
        citations_id="block-AA",
        chunks=[Chunk(chunk_id="chunk-1", text="Supporting source text")],
    )
    assert "The answer is already known from an upstream tool." in (
        ctx.answer_summary_markdown()
    )
    assert "[block-AA-0]" in ctx.context_markdown()
    assert "Supporting source text" in ctx.context_markdown()
