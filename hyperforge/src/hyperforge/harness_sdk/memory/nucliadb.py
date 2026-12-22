from __future__ import annotations

import heapq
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
    InputConversationField,
)
from nucliadb_models.filters import FilterExpression
from nucliadb_models.search import (
    CatalogRequest,
    FindOptions,
    FindRequest,
    RerankerName,
    ResourceProperties,
)
from nucliadb_models.writer import CreateResourcePayload
from nucliadb_sdk import NucliaDBAsync, exceptions
from pydantic import BaseModel, Field

from .._nucliadb import CATALOG_PAGE_SIZE, NucliaDBNamespace, json_message, safe_id
from ..models import HarnessMemory

# Memories use the NucliaMemory (nuclia.sdk.memory) storage layout for global
# entries so the KB memory data-augmentation task can extract facts from them:
# resource `memory-global-entries-{session}`, entries in conversation field
# `__memory__{session}` and facts in `da-facts-memory-c-__memory__{session}`.
MEMORY_RESOURCE_PREFIX = "memory-global-entries-"
MEMORY_FIELD_PREFIX = "__memory__"
FACTS_FIELD_PREFIX = "da-facts-"
MEMORY_TASK_IDENT = "memory"
MEMORY_KIND = "memory"
_SCOPE_METADATA_KEY = "harness_scope"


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


class NucliaDBHarnessMemory(NucliaDBNamespace):
    """`HarnessMemoryProtocol` backed by a NucliaDB knowledge box.

    Memories are NucliaMemory global entries of session `{namespace}-{scope}`
    (one resource per scope labelled `hyperforge/{namespace}:memory`, one
    message per memory). When the KB memory task has been initialized
    separately (nuclia.py `NucliaMemory.initialize(
    labels=["hyperforge/{namespace}:memory"])`), facts are extracted from them
    and `semantic_recall=True` searches entries and facts.
    """

    def __init__(
        self,
        client: NucliaDBAsync,
        kbid: str,
        *,
        namespace: str = "harness",
        semantic_recall: bool = False,
    ) -> None:
        super().__init__(client, kbid, namespace=namespace)
        # Semantic recall needs a KB with processing (embeddings + facts);
        # otherwise recall is a substring match over the scope's entries.
        self.semantic_recall = semantic_recall

    def _memory_session(self, scope: str) -> str:
        return f"{self.namespace}-{safe_id(scope)}"

    async def remember(self, memory: HarnessMemory) -> None:
        session = self._memory_session(memory.scope)
        slug = _memory_slug(session)
        field_id = _entries_field_id(session)
        content = _EntryContent(
            text=memory.text,
            metadata={**memory.metadata, _SCOPE_METADATA_KEY: memory.scope},
        ).model_dump_json(exclude_none=True)
        message = json_message(memory.id, memory.created_datetime, content)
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
                    usermetadata=self.labelled(MEMORY_KIND),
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
            async for message in self.iter_messages(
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
                elif (item[0], item[1]) > (newest[0][0], newest[0][1]):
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
        async for message in self.iter_messages(slug, facts_field):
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
            page_size = CATALOG_PAGE_SIZE
            if limit is not None:
                page_size = min(page_size, limit - yielded)
            response = await self.client.catalog(
                kbid=self.kbid,
                content=CatalogRequest(
                    filter_expression=self.label_filter(MEMORY_KIND),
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
