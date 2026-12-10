from __future__ import annotations

import hashlib
import heapq
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from nucliadb_models import filters
from nucliadb_models.augment import (
    AugmentedConversationField,
    AugmentedConversationMessage,
    AugmentFields,
    AugmentRequest,
)
from nucliadb_models.common import FieldTypeName
from nucliadb_models.conversation import (
    Conversation,
    InputConversationField,
    InputMessage,
    InputMessageContent,
    Message,
    MessageFormat,
)
from nucliadb_models.filters import CatalogFilterExpression, FilterExpression, Label
from nucliadb_models.metadata import Extra, UserClassification, UserMetadata
from nucliadb_models.search import (
    CatalogRequest,
    FindOptions,
    FindRequest,
    RerankerName,
    ResourceProperties,
    SortField,
    SortOptions,
    SortOrder,
)
from nucliadb_models.writer import CreateResourcePayload, UpdateResourcePayload
from nucliadb_sdk import NucliaDBAsync, exceptions
from pydantic import BaseModel, Field

from ..models import HarnessConversation, HarnessEvent, HarnessMemory

# Memories use the NucliaMemory (nuclia.sdk.memory) storage layout for global
# entries so the KB memory data-augmentation task can extract facts from them:
# resource `memory-global-entries-{session}`, entries in conversation field
# `__memory__{session}` and facts in `da-facts-memory-c-__memory__{session}`.
MEMORY_RESOURCE_PREFIX = "memory-global-entries-"
MEMORY_FIELD_PREFIX = "__memory__"
FACTS_FIELD_PREFIX = "da-facts-"
MEMORY_TASK_IDENT = "memory"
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


class _EntryContent(BaseModel):
    """JSON payload of a memory entry message (NucliaMemory `EntryContent`)."""

    text: str
    reasoning: str | None = None
    metadata: dict[str, Any] | None = None


class _FactContent(BaseModel):
    """JSON payload of a fact message written by the memory task."""

    text: str
    reasoning: str | None = None
    related_entry_ids: list[str] = Field(default_factory=list)


def _safe_id(value: str) -> str:
    if _SAFE_ID.match(value) and len(value) <= 100:
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:32]


class NucliaDBHarnessStorage:
    """`HarnessStorageProtocol` backed by a NucliaDB knowledge box.

    - Conversations are resources (`{namespace}-conversation-{id}`); the
      conversation record lives in `extra.metadata` and events are messages
      of the `events` conversation field.
    - Memories are NucliaMemory global entries of session `{namespace}-{scope}`
      (one resource per scope, one message per memory). When the KB memory task
      has been initialized separately (nuclia.py `NucliaMemory.initialize(
      labels=["hyperforge/{namespace}:memory"])`), facts are extracted from them
      and `semantic_recall=True` searches entries and facts.
    - Resources are labelled `hyperforge/{namespace}:conversation` or
      `hyperforge/{namespace}:memory`; listings filter on that label only.
    """

    def __init__(
        self,
        client: NucliaDBAsync,
        kbid: str,
        *,
        namespace: str = "harness",
        semantic_recall: bool = False,
    ) -> None:
        if not _SAFE_ID.match(namespace):
            raise ValueError(f"Invalid namespace: {namespace!r}")
        self.client = client
        self.kbid = kbid
        self.namespace = namespace
        # Semantic recall needs a KB with processing (embeddings + facts);
        # otherwise recall is a substring match over the scope's entries.
        self.semantic_recall = semantic_recall
        # Instances are per session (one conversation), so keep its last known
        # record for `append_event` to bump `updated_datetime` without a read.
        self._conversation: HarnessConversation | None = None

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
        self._conversation = conversation.model_copy(deep=True)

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
            self._conversation = conversation.model_copy(deep=True)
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
            raise ValueError(f"Conversation not found: {conversation.id}") from exc
        self._conversation = conversation.model_copy(deep=True)

    async def append_event(self, event: HarnessEvent) -> None:
        await self.client.add_conversation_message_by_slug(
            kbid=self.kbid,
            slug=self._conversation_slug(event.conversation_id),
            field_id=EVENTS_FIELD_ID,
            content=[
                _message(event.id, event.created_datetime, event.model_dump_json())
            ],
        )
        conversation = self._conversation
        if conversation is None or conversation.id != event.conversation_id:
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
        async for message in self._iter_messages(
            self._conversation_slug(conversation_id), EVENTS_FIELD_ID
        ):
            yield HarnessEvent.model_validate_json(message.content.text or "")

    # Memories

    def _memory_session(self, scope: str) -> str:
        return f"{self.namespace}-{_safe_id(scope)}"

    async def remember(self, memory: HarnessMemory) -> None:
        session = self._memory_session(memory.scope)
        slug = _memory_slug(session)
        field_id = _entries_field_id(session)
        content = _EntryContent(
            text=memory.text,
            metadata={**memory.metadata, _SCOPE_METADATA_KEY: memory.scope},
        ).model_dump_json(exclude_none=True)
        message = _message(memory.id, memory.created_datetime, content)
        try:
            await self.client.add_conversation_message_by_slug(
                kbid=self.kbid, slug=slug, field_id=field_id, content=[message]
            )
            return
        except exceptions.NotFoundError:
            pass
        try:
            await self.client.create_resource(
                kbid=self.kbid,
                content=CreateResourcePayload(
                    slug=slug,
                    title=f"Memory global entries - {session}",
                    usermetadata=self._labelled(MEMORY_KIND),
                    conversations={
                        field_id: InputConversationField(messages=[message])
                    },
                ),
            )
        except exceptions.ConflictError:
            # Another writer created the scope's resource first; append instead.
            await self.client.add_conversation_message_by_slug(
                kbid=self.kbid, slug=slug, field_id=field_id, content=[message]
            )

    async def recall(
        self,
        *,
        scope: str,
        query: str,
        limit: int = 4,
    ) -> list[HarnessMemory]:
        if not self.semantic_recall or not query.strip():
            return await self.list_memories(scope=scope, query=query, limit=limit)
        session = self._memory_session(scope)
        entries_field = _entries_field_id(session)
        facts_field = _facts_field_id(session)
        response = await self.client.find(
            kbid=self.kbid,
            content=FindRequest(
                query=query,
                features=[FindOptions.SEMANTIC, FindOptions.KEYWORD],
                filter_expression=FilterExpression(
                    field=filters.And(
                        operands=[
                            filters.Resource(slug=_memory_slug(session)),
                            filters.Or(
                                operands=[
                                    filters.Field(
                                        type=FieldTypeName.CONVERSATION,
                                        name=entries_field,
                                    ),
                                    filters.Field(
                                        type=FieldTypeName.CONVERSATION,
                                        name=facts_field,
                                    ),
                                ]
                            ),
                        ]
                    )
                ),
                top_k=max(1, limit),
                rephrase=False,
                reranker=RerankerName.NOOP,
            ),
        )
        # Paragraph ids are `{rid}/c/{field}/{message}/{start-end}`; matches
        # are ranked, so keep the first paragraph per message.
        message_ids = list(
            dict.fromkeys("/".join(pid.split("/")[:4]) for pid in response.best_matches)
        )
        if not message_ids:
            return []
        augmented = await self.client.augment(
            kbid=self.kbid,
            content=AugmentRequest(
                fields=[
                    AugmentFields(
                        given=message_ids, conversation_message_content_text=True
                    )
                ]
            ),
        )
        messages: dict[str, AugmentedConversationMessage] = {}
        for field_key, field in augmented.fields.items():
            if not isinstance(field, AugmentedConversationField):
                continue
            for augmented_message in field.messages or []:
                messages[f"{field_key}/{augmented_message.ident}"] = augmented_message
        results: list[HarnessMemory] = []
        for message_id in message_ids:
            item = messages.get(message_id)
            if item is None or not item.text:
                continue
            field_name = message_id.split("/")[2]
            timestamp = item.timestamp or datetime.now(timezone.utc)
            if field_name == facts_field:
                # Facts are derived by the KB memory task; they are forgotten
                # together with their source entries (`related_entry_ids`).
                fact = _FactContent.model_validate_json(item.text)
                results.append(
                    HarnessMemory(
                        id=item.ident,
                        scope=scope,
                        text=fact.text,
                        metadata={
                            "kind": "fact",
                            "related_entry_ids": fact.related_entry_ids,
                        },
                        created_datetime=timestamp,
                    )
                )
            else:
                results.append(
                    _memory_from_entry(item.ident, timestamp, item.text, scope)
                )
        return results

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        query: str = "",
        limit: int = 100,
    ) -> list[HarnessMemory]:
        needle = query.casefold().strip()
        limit = max(1, limit)
        sessions = (
            _single(self._memory_session(scope))
            if scope is not None
            else self._iter_memory_sessions()
        )
        # Min-heap of the newest `limit` matches across scopes.
        newest: list[tuple[datetime, int, HarnessMemory]] = []
        counter = 0
        async for session in sessions:
            matched = 0
            async for message in self._iter_messages(
                _memory_slug(session), _entries_field_id(session), recent_first=True
            ):
                memory = _memory_from_entry(
                    message.ident or "",
                    message.timestamp or datetime.now(timezone.utc),
                    message.content.text or "",
                    session,
                )
                if scope is not None and memory.scope != scope:
                    continue
                if needle and needle not in memory.text.casefold():
                    continue
                counter += 1
                item = (memory.created_datetime, counter, memory)
                if len(newest) < limit:
                    heapq.heappush(newest, item)
                elif item > newest[0]:
                    heapq.heapreplace(newest, item)
                matched += 1
                # Entries come newest first: older ones in this scope can't
                # make the cut anymore.
                if matched >= limit:
                    break
        return [memory for _, _, memory in sorted(newest)]

    async def forget(self, memory_id: str, *, scope: str) -> None:
        session = self._memory_session(scope)
        slug = _memory_slug(session)
        try:
            await self.client.delete_conversation_message_by_slug(
                kbid=self.kbid,
                slug=slug,
                field_id=_entries_field_id(session),
                message_id=memory_id,
            )
        except exceptions.NotFoundError:
            return
        # Drop facts the memory task derived solely from this entry.
        facts_field = _facts_field_id(session)
        async for message in self._iter_messages(slug, facts_field):
            fact = _FactContent.model_validate_json(message.content.text or "")
            if fact.related_entry_ids == [memory_id]:
                await self.client.delete_conversation_message_by_slug(
                    kbid=self.kbid,
                    slug=slug,
                    field_id=facts_field,
                    message_id=message.ident,
                )

    async def _iter_memory_sessions(
        self, *, limit: int | None = None
    ) -> AsyncIterator[str]:
        """Yield the memory sessions (one per scope) of this namespace."""
        yielded = 0
        page = 0
        while limit is None or yielded < limit:
            page_size = _CATALOG_PAGE_SIZE
            if limit is not None:
                page_size = min(page_size, limit - yielded)
            response = await self.client.catalog(
                kbid=self.kbid,
                content=CatalogRequest(
                    filter_expression=self._label_filter(MEMORY_KIND),
                    page_number=page,
                    page_size=page_size,
                    show=[ResourceProperties.BASIC],
                ),
            )
            for resource in response.resources.values():
                if not resource.slug:
                    continue
                yield resource.slug.removeprefix(MEMORY_RESOURCE_PREFIX)
                yielded += 1
                if limit is not None and yielded >= limit:
                    return
            if not response.fulltext or not response.fulltext.next_page:
                return
            page += 1

    # Helpers

    async def _get_conversation_page(
        self, slug: str, field_id: str, page: int
    ) -> Conversation | None:
        try:
            field = await self.client.get_resource_field_by_slug(
                kbid=self.kbid,
                slug=slug,
                field_type="conversation",
                field_id=field_id,
                query_params={"show": ["value"], "page": page},
            )
        except exceptions.NotFoundError:
            return None
        return field.value if isinstance(field.value, Conversation) else None

    async def _iter_messages(
        self, slug: str, field_id: str, *, recent_first: bool = False
    ) -> AsyncIterator[Message]:
        first = await self._get_conversation_page(slug, field_id, 1)
        if first is None:
            return
        pages = max(1, first.pages or 0)
        order = range(pages, 0, -1) if recent_first else range(1, pages + 1)
        for page in order:
            value = (
                first
                if page == 1
                else await self._get_conversation_page(slug, field_id, page)
            )
            if value is None:
                return
            messages = value.messages or []
            for message in reversed(messages) if recent_first else messages:
                # Deleted messages are kept as tombstones with empty content.
                if message.content is None or not message.content.text:
                    continue
                yield message


async def _single(value: str) -> AsyncIterator[str]:
    yield value


def _memory_slug(session: str) -> str:
    return f"{MEMORY_RESOURCE_PREFIX}{session}"


def _entries_field_id(session: str) -> str:
    return f"{MEMORY_FIELD_PREFIX}{session}"


def _facts_field_id(session: str) -> str:
    return f"{FACTS_FIELD_PREFIX}{MEMORY_TASK_IDENT}-c-{MEMORY_FIELD_PREFIX}{session}"


def _memory_from_entry(
    ident: str, timestamp: datetime, text: str, default_scope: str
) -> HarnessMemory:
    content = _EntryContent.model_validate_json(text)
    metadata = dict(content.metadata or {})
    scope = metadata.pop(_SCOPE_METADATA_KEY, default_scope)
    return HarnessMemory(
        id=ident,
        scope=scope,
        text=content.text,
        metadata=metadata,
        created_datetime=timestamp,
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
