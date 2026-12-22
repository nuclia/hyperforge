from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from ..models import HarnessConversation, HarnessEvent, HarnessEventPage


class HarnessStorageProtocol(Protocol):
    async def create_conversation(self, conversation: HarnessConversation) -> None: ...

    async def get_conversation(
        self, conversation_id: str
    ) -> HarnessConversation | None: ...

    async def list_conversations(
        self, *, limit: int = 50
    ) -> list[HarnessConversation]: ...

    async def update_conversation(self, conversation: HarnessConversation) -> None: ...

    async def append_event(self, event: HarnessEvent) -> None: ...

    def iter_events(
        self,
        conversation_id: str,
        *,
        pointer: str | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[HarnessEvent]: ...

    async def list_events(
        self,
        conversation_id: str,
        *,
        limit: int = 100,
        pointer: str | None = None,
    ) -> HarnessEventPage: ...
