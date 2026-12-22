from __future__ import annotations

from collections import defaultdict
from collections.abc import AsyncIterator

from ..models import HarnessConversation, HarnessEvent, HarnessEventPage


class InMemoryHarnessStorage:
    """Process-local storage intended for tests and ephemeral harnesses."""

    def __init__(self) -> None:
        self.conversations: dict[str, HarnessConversation] = {}
        self.events: dict[str, list[HarnessEvent]] = defaultdict(list)

    async def create_conversation(self, conversation: HarnessConversation) -> None:
        if conversation.id in self.conversations:
            raise ValueError(f"Conversation already exists: {conversation.id}")
        self.conversations[conversation.id] = conversation.model_copy(deep=True)

    async def get_conversation(
        self, conversation_id: str
    ) -> HarnessConversation | None:
        conversation = self.conversations.get(conversation_id)
        return conversation.model_copy(deep=True) if conversation is not None else None

    async def list_conversations(self, *, limit: int = 50) -> list[HarnessConversation]:
        ordered = sorted(
            self.conversations.values(),
            key=lambda item: item.updated_datetime,
            reverse=True,
        )
        return [item.model_copy(deep=True) for item in ordered[: max(1, limit)]]

    async def update_conversation(self, conversation: HarnessConversation) -> None:
        if conversation.id not in self.conversations:
            raise ValueError(f"Conversation not found: {conversation.id}")
        self.conversations[conversation.id] = conversation.model_copy(deep=True)

    async def append_event(self, event: HarnessEvent) -> None:
        self.events[event.conversation_id].append(event.model_copy(deep=True))
        conversation = self.conversations.get(event.conversation_id)
        if (
            conversation is not None
            and event.created_datetime > conversation.updated_datetime
        ):
            self.conversations[event.conversation_id] = conversation.model_copy(
                update={"updated_datetime": event.created_datetime}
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
        stored = self.events.get(conversation_id, ())
        start = 0
        if pointer:
            idx = next(
                (i for i, ev in enumerate(stored) if ev.id == pointer),
                None,
            )
            if idx is None:
                return
            start = idx + 1
        sliced = stored[start:] if limit is None else stored[start : start + limit]
        for event in sliced:
            yield event.model_copy(deep=True)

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
