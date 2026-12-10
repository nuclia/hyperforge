from __future__ import annotations

import hashlib
import re
from collections.abc import AsyncIterator
from datetime import datetime

from lru import LRU
from nuclia.lib.kb import AsyncNucliaDBClient
from nuclia.sdk.memory import AsyncNucliaMemory, Entry
from nucliadb_models.conversation import (
    Conversation,
    InputConversationField,
    InputMessage,
    InputMessageContent,
    MessageFormat,
)
from nucliadb_models.filters import CatalogFilterExpression, Label
from nucliadb_models.metadata import Extra, UserClassification, UserMetadata
from nucliadb_models.search import (
    CatalogRequest,
    ResourceProperties,
    SortField,
    SortOptions,
    SortOrder,
)
from nucliadb_models.writer import CreateResourcePayload, UpdateResourcePayload
from nucliadb_sdk import exceptions

from ..models import HarnessConversation, HarnessEvent, HarnessMemory

# Memories are NucliaMemory global entries: resource `memory-global-entries-{session}`.
MEMORY_RESOURCE_PREFIX = "memory-global-entries-"
_SCOPE_METADATA_KEY = "harness_scope"
EVENTS_FIELD_ID = "events"
_CONVERSATION_EXTRA_KEY = "harness_conversation"
# Every resource the harness writes carries a `hyperforge/{namespace}:{kind}`
# label. Listings filter on it alone; the whole labelset marks agent data.
LABELSET = "hyperforge"
CONVERSATION_KIND = "conversation"
MEMORY_KIND = "memory"
_SAFE_ID = re.compile(r"^[a-zA-Z0-9:_-]+$")
_CATALOG_PAGE_SIZE = 200
_CONVERSATION_CACHE_SIZE = 1024


def _safe_id(value: str) -> str:
    if _SAFE_ID.match(value) and len(value) <= 100:
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:32]


class NucliaDBHarnessStorage:
    """`HarnessStorageProtocol` backed by a NucliaDB knowledge box.

    - Conversations are resources (`{namespace}-conversation-{id}`); the
      conversation record lives in `extra.metadata` and events are messages
      of the `events` conversation field.
    - Memories go through `AsyncNucliaMemory` as global entries of session
      `{namespace}-{scope}`. When the KB memory task has been initialized
      (`AsyncNucliaMemory.initialize(labels=["hyperforge/{namespace}:memory"])`),
      facts are extracted from them and `semantic_recall=True` searches those.
    - Resources are labelled `hyperforge/{namespace}:conversation` or
      `hyperforge/{namespace}:memory`; listings filter on that label only.
    """

    def __init__(
        self,
        db: AsyncNucliaDBClient,
        *,
        namespace: str = "harness",
        semantic_recall: bool = False,
    ) -> None:
        if not _SAFE_ID.match(namespace):
            raise ValueError(f"Invalid namespace: {namespace!r}")
        self.db = db
        self.client = db.ndb
        self.kbid = db.kbid
        self.namespace = namespace
        # Semantic recall needs a KB with processing (embeddings + facts);
        # otherwise recall is a substring match over the scope's entries.
        self.semantic_recall = semantic_recall
        self.memory = AsyncNucliaMemory()
        # Last known record per conversation, so `append_event` can bump
        # `updated_datetime` without reading the resource back every time.
        self._conversations: LRU = LRU(_CONVERSATION_CACHE_SIZE)

    def _labelled(self, kind: str) -> UserMetadata:
        return UserMetadata(
            classifications=[
                UserClassification(labelset=LABELSET, label=f"{self.namespace}:{kind}")
            ]
        )

    def _label_filter(self, kind: str) -> CatalogFilterExpression:
        return CatalogFilterExpression(
            resource=Label(labelset=LABELSET, label=f"{self.namespace}:{kind}")
        )

    # Conversations

    def _conversation_slug(self, conversation_id: str) -> str:
        return f"{self.namespace}-conversation-{_safe_id(conversation_id)}"

    async def create_conversation(self, conversation: HarnessConversation) -> None:
        try:
            await self.client.create_resource(
                kbid=self.kbid,
                content=CreateResourcePayload(
                    slug=self._conversation_slug(conversation.id),
                    title=conversation.title,
                    extra=_conversation_extra(conversation),
                    usermetadata=self._labelled(CONVERSATION_KIND),
                    conversations={EVENTS_FIELD_ID: InputConversationField()},
                ),
            )
        except exceptions.ConflictError as exc:
            raise ValueError(f"Conversation already exists: {conversation.id}") from exc
        self._conversations[conversation.id] = conversation.model_copy(deep=True)

    async def get_conversation(
        self, conversation_id: str
    ) -> HarnessConversation | None:
        try:
            resource = await self.client.get_resource_by_slug(
                kbid=self.kbid,
                slug=self._conversation_slug(conversation_id),
                query_params={"show": ["extra"]},
            )
        except exceptions.NotFoundError:
            return None
        conversation = _conversation_from_extra(resource.extra)
        if conversation is not None:
            self._conversations[conversation_id] = conversation.model_copy(deep=True)
        return conversation

    async def list_conversations(self, *, limit: int = 50) -> list[HarnessConversation]:
        response = await self.client.catalog(
            kbid=self.kbid,
            content=CatalogRequest(
                filter_expression=self._label_filter(CONVERSATION_KIND),
                sort=SortOptions(field=SortField.MODIFIED, order=SortOrder.DESC),
                page_size=max(1, limit),
                show=[ResourceProperties.EXTRA],
            ),
        )
        conversations = [
            conversation
            for resource in response.resources.values()
            if (conversation := _conversation_from_extra(resource.extra)) is not None
        ]
        conversations.sort(key=lambda item: item.updated_datetime, reverse=True)
        return conversations[: max(1, limit)]

    async def update_conversation(self, conversation: HarnessConversation) -> None:
        try:
            await self.client.update_resource_by_slug(
                kbid=self.kbid,
                rslug=self._conversation_slug(conversation.id),
                content=UpdateResourcePayload(
                    title=conversation.title,
                    extra=_conversation_extra(conversation),
                ),
            )
        except exceptions.NotFoundError as exc:
            self._conversations.pop(conversation.id, None)
            raise ValueError(f"Conversation not found: {conversation.id}") from exc
        self._conversations[conversation.id] = conversation.model_copy(deep=True)

    async def append_event(self, event: HarnessEvent) -> None:
        await self.client.add_conversation_message_by_slug(
            kbid=self.kbid,
            slug=self._conversation_slug(event.conversation_id),
            field_id=EVENTS_FIELD_ID,
            content=[
                _message(event.id, event.created_datetime, event.model_dump_json())
            ],
        )
        conversation = self._conversations.get(event.conversation_id)
        if conversation is None:
            conversation = await self.get_conversation(event.conversation_id)
        if (
            conversation is not None
            and event.created_datetime > conversation.updated_datetime
        ):
            await self.update_conversation(
                conversation.model_copy(
                    update={"updated_datetime": event.created_datetime}
                )
            )

    async def iter_events(self, conversation_id: str) -> AsyncIterator[HarnessEvent]:
        async for text in self._iter_messages(
            self._conversation_slug(conversation_id), EVENTS_FIELD_ID
        ):
            yield HarnessEvent.model_validate_json(text)

    # Memories

    def _memory_session(self, scope: str) -> str:
        return f"{self.namespace}-{_safe_id(scope)}"

    async def remember(self, memory: HarnessMemory) -> None:
        await self.memory.remember(
            text=memory.text,
            session_id=self._memory_session(memory.scope),
            entry_id=memory.id,
            timestamp=memory.created_datetime,
            metadata={**memory.metadata, _SCOPE_METADATA_KEY: memory.scope},
            resource_labels=[f"{LABELSET}/{self.namespace}:{MEMORY_KIND}"],
            ndb=self.db,
        )

    async def recall(
        self,
        *,
        scope: str,
        query: str,
        limit: int = 20,
    ) -> list[HarnessMemory]:
        if not self.semantic_recall or not query.strip():
            return await self.list_memories(scope=scope, query=query, limit=limit)
        session = self._memory_session(scope)
        blocks = await self.memory.recall(
            query,
            resource=f"{MEMORY_RESOURCE_PREFIX}{session}",
            session_id=session,
            top_k=max(1, limit),
            ndb=self.db,
        )
        results: dict[str, HarnessMemory] = {}
        for block in blocks:
            if block.entry is not None:
                item = _memory_from_entry(block.entry, scope)
            elif block.fact is not None:
                # Facts are derived by the KB memory task; they are forgotten
                # together with their source entries (`related_entry_ids`).
                item = HarnessMemory(
                    id=block.fact.id,
                    scope=scope,
                    text=block.fact.content.text,
                    metadata={
                        "kind": "fact",
                        "related_entry_ids": block.fact.content.related_entry_ids,
                    },
                    created_datetime=block.fact.timestamp,
                )
            else:
                continue
            results.setdefault(item.id, item)
        return list(results.values())

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        query: str = "",
        limit: int = 100,
    ) -> list[HarnessMemory]:
        needle = query.casefold().strip()
        sessions = (
            [self._memory_session(scope)]
            if scope is not None
            else await self._memory_sessions()
        )
        values: list[HarnessMemory] = []
        for session in sessions:
            async for entry in self.memory.entries(
                session_id=session, recent_first=False, ndb=self.db
            ):
                memory = _memory_from_entry(entry, session)
                if scope is not None and memory.scope != scope:
                    continue
                if needle and needle not in memory.text.casefold():
                    continue
                values.append(memory)
        values.sort(key=lambda item: item.created_datetime)
        return values[-max(1, limit) :]

    async def forget(self, memory_id: str) -> None:
        # The protocol only gives us the id, so fan out over every scope.
        # Forgetting a missing entry is a no-op.
        for session in await self._memory_sessions():
            await self.memory.forget_entry(
                session_id=session, entry_id=memory_id, ndb=self.db
            )

    async def _memory_sessions(self) -> list[str]:
        sessions: list[str] = []
        page = 0
        while True:
            response = await self.client.catalog(
                kbid=self.kbid,
                content=CatalogRequest(
                    filter_expression=self._label_filter(MEMORY_KIND),
                    page_number=page,
                    page_size=_CATALOG_PAGE_SIZE,
                    show=[ResourceProperties.BASIC],
                ),
            )
            sessions.extend(
                resource.slug.removeprefix(MEMORY_RESOURCE_PREFIX)
                for resource in response.resources.values()
                if resource.slug
            )
            if not response.fulltext or not response.fulltext.next_page:
                return sessions
            page += 1

    # Helpers

    async def _iter_messages(self, slug: str, field_id: str) -> AsyncIterator[str]:
        page = 1
        while True:
            try:
                field = await self.client.get_resource_field_by_slug(
                    kbid=self.kbid,
                    slug=slug,
                    field_type="conversation",
                    field_id=field_id,
                    query_params={"show": ["value"], "page": page},
                )
            except exceptions.NotFoundError:
                return
            value = field.value
            if not isinstance(value, Conversation):
                return
            for message in value.messages or []:
                # Deleted messages are kept as tombstones with empty content.
                if message.content is None or not message.content.text:
                    continue
                yield message.content.text
            if page >= (value.pages or 0):
                return
            page += 1


def _memory_from_entry(entry: Entry, default_scope: str) -> HarnessMemory:
    metadata = dict(entry.content.metadata or {})
    scope = metadata.pop(_SCOPE_METADATA_KEY, default_scope)
    return HarnessMemory(
        id=entry.id,
        scope=scope,
        text=entry.content.text,
        metadata=metadata,
        created_datetime=entry.timestamp,
    )


def _message(ident: str, timestamp: datetime, text: str) -> InputMessage:
    return InputMessage(
        ident=ident,
        timestamp=timestamp,
        content=InputMessageContent(text=text, format=MessageFormat.JSON),
    )


def _conversation_extra(conversation: HarnessConversation) -> Extra:
    # Stored as a JSON string: Extra.metadata round-trips through a protobuf
    # Struct, which would turn ints into floats.
    return Extra(metadata={_CONVERSATION_EXTRA_KEY: conversation.model_dump_json()})


def _conversation_from_extra(extra: Extra | None) -> HarnessConversation | None:
    if extra is None or _CONVERSATION_EXTRA_KEY not in extra.metadata:
        return None
    return HarnessConversation.model_validate_json(
        extra.metadata[_CONVERSATION_EXTRA_KEY]
    )


__all__ = ["NucliaDBHarnessStorage"]
