from __future__ import annotations

from collections.abc import AsyncIterator

from nucliadb_models.conversation import (
    InputConversationField,
)
from nucliadb_models.metadata import Extra
from nucliadb_models.search import (
    CatalogRequest,
    ResourceProperties,
    SortField,
    SortOptions,
    SortOrder,
)
from nucliadb_models.writer import CreateResourcePayload, UpdateResourcePayload
from nucliadb_sdk import NucliaDBAsync, exceptions

from .._nucliadb import NucliaDBNamespace, json_message, safe_id
from ..models import HarnessConversation, HarnessEvent, HarnessEventPage

EVENTS_FIELD_ID = "events"
_CONVERSATION_EXTRA_KEY = "harness_conversation"
CONVERSATION_KIND = "conversation"


class NucliaDBHarnessStorage(NucliaDBNamespace):
    """`HarnessStorageProtocol` backed by a NucliaDB knowledge box.

    Conversations are resources (`{namespace}-conversation-{id}`) labelled
    `hyperforge/{namespace}:conversation`; the conversation record lives in
    `extra.metadata` and events are messages of the `events` conversation field.
    """

    def __init__(
        self, client: NucliaDBAsync, kbid: str, *, namespace: str = "harness"
    ) -> None:
        super().__init__(client, kbid, namespace=namespace)
        # Instances are per session (one conversation), so keep its last known
        # record for `append_event` to bump `updated_datetime` without a read.
        self._conversation: HarnessConversation | None = None

    # Conversations

    def _conversation_slug(self, conversation_id: str) -> str:
        return f"{self.namespace}-conversation-{safe_id(conversation_id)}"

    async def create_conversation(self, conversation: HarnessConversation) -> None:
        try:
            await self.client.create_resource(
                kbid=self.kbid,
                content=CreateResourcePayload(
                    slug=self._conversation_slug(conversation.id),
                    title=conversation.title,
                    extra=_conversation_extra(conversation),
                    usermetadata=self.labelled(CONVERSATION_KIND),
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
                filter_expression=self.label_filter(CONVERSATION_KIND),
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
                json_message(event.id, event.created_datetime, event.model_dump_json())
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

    async def iter_events(
        self,
        conversation_id: str,
        *,
        pointer: str | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[HarnessEvent]:
        if limit is not None and limit <= 0:
            return
        seen_pointer = not pointer
        emitted = 0
        async for message in self.iter_messages(
            self._conversation_slug(conversation_id), EVENTS_FIELD_ID
        ):
            ev = HarnessEvent.model_validate_json(message.content.text or "")
            if not seen_pointer:
                if ev.id == pointer:
                    seen_pointer = True
                continue
            yield ev
            emitted += 1
            if limit is not None and emitted >= limit:
                return

    async def list_events(
        self,
        conversation_id: str,
        *,
        limit: int = 100,
        pointer: str | None = None,
    ) -> HarnessEventPage:
        page_size = max(1, limit)
        fetched = [
            ev
            async for ev in self.iter_events(
                conversation_id, pointer=pointer, limit=page_size + 1
            )
        ]
        has_more = len(fetched) > page_size
        items = fetched[:page_size]
        next_pointer = items[-1].id if has_more and items else None
        return HarnessEventPage(
            items=items,
            next_pointer=next_pointer,
            has_more=has_more,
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
