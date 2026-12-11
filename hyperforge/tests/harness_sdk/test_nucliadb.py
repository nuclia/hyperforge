import uuid
from collections.abc import AsyncIterator

import pytest
from nucliadb_models.conversation import (
    InputConversationField,
    InputMessage,
    InputMessageContent,
)
from nucliadb_models.resource import KnowledgeBoxObj
from nucliadb_models.writer import CreateResourcePayload
from nucliadb_sdk import NucliaDBAsync

from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessConversation,
    HarnessEventType,
    HarnessMemory,
)
from hyperforge.harness_sdk.clients import ModelDelta
from hyperforge.harness_sdk.memory import NucliaDBHarnessMemory
from hyperforge.harness_sdk.storage import NucliaDBHarnessStorage


class EchoModel:
    async def stream(self, **kwargs) -> AsyncIterator[ModelDelta]:
        roles = ",".join(message.role for message in kwargs["messages"])
        yield ModelDelta(text=roles, input_tokens=1, output_tokens=1)


@pytest.fixture
async def intruders(sdk_async: NucliaDBAsync, kb: KnowledgeBoxObj) -> None:
    # Non-agent resources whose slugs collide with the harness prefixes must be
    # ignored: only `hyperforge/*` labelled resources belong to the harness.
    for slug, field_id in (
        ("harness-conversation-intruder", "events"),
        ("memory-global-entries-harness-intruder", "__memory__harness-intruder"),
    ):
        message = InputMessage(
            ident="x", content=InputMessageContent(text='{"text": "python"}')
        )
        await sdk_async.create_resource(
            kbid=kb.uuid,
            content=CreateResourcePayload(
                slug=slug,
                title="not an agent",
                conversations={field_id: InputConversationField(messages=[message])},
            ),
        )


@pytest.fixture
def storage(
    intruders: None, sdk_async: NucliaDBAsync, kb: KnowledgeBoxObj
) -> NucliaDBHarnessStorage:
    return NucliaDBHarnessStorage(sdk_async, kb.uuid)


@pytest.fixture
def memory(
    intruders: None, sdk_async: NucliaDBAsync, kb: KnowledgeBoxObj
) -> NucliaDBHarnessMemory:
    return NucliaDBHarnessMemory(sdk_async, kb.uuid)


async def test_conversation_resumes_from_nucliadb(
    storage: NucliaDBHarnessStorage,
) -> None:
    conversation = HarnessConversation(
        id=uuid.uuid4().hex, title="hello", metadata={"count": 3}
    )
    await storage.create_conversation(conversation)
    assert await storage.get_conversation(conversation.id) == conversation
    with pytest.raises(ValueError):
        await storage.create_conversation(conversation)

    first = AgentHarness(
        model="m",
        model_client=EchoModel(),
        storage=storage,
        conversation_id=conversation.id,
    )
    [event async for event in first.run("hi")]

    resumed = AgentHarness(
        model="m",
        model_client=EchoModel(),
        storage=storage,
        conversation_id=conversation.id,
    )
    events = [event async for event in resumed.run("again")]
    answer = "".join(
        event.payload["text"]
        for event in events
        if event.type == HarnessEventType.TEXT_DELTA
    )
    assert answer == "system,user,assistant,user"

    stored = [event async for event in storage.iter_events(conversation.id)]
    assert stored[-1].type == HarnessEventType.TURN_COMPLETED
    updated = await storage.get_conversation(conversation.id)
    assert updated is not None
    assert updated.updated_datetime == stored[-1].created_datetime
    assert [item.id for item in await storage.list_conversations()] == [conversation.id]


async def test_memories_roundtrip(memory: NucliaDBHarnessMemory) -> None:
    likes = HarnessMemory(
        id=uuid.uuid4().hex,
        scope="user_project",
        text="Likes Python",
        metadata={"k": 1},
    )
    tooling = HarnessMemory(id=uuid.uuid4().hex, scope="user_project", text="Uses uv")
    other = HarnessMemory(
        id=uuid.uuid4().hex, scope="odd scope / spaces", text="python elsewhere"
    )
    for item in (likes, tooling, other):
        await memory.remember(item)

    assert await memory.recall(scope="user_project", query="python") == [likes]
    assert await memory.list_memories(query="PYTHON") == [likes, other]
    assert await memory.list_memories(limit=1) == [other]
    assert {item.scope for item in await memory.list_memories()} == {
        "user_project",
        "odd scope / spaces",
    }

    other_namespace = NucliaDBHarnessMemory(
        memory.client, memory.kbid, namespace="other"
    )
    assert await other_namespace.list_memories() == []

    await memory.forget(likes.id, scope="user_project")
    await memory.forget("missing", scope="user_project")
    assert await memory.recall(scope="user_project", query="") == [tooling]
