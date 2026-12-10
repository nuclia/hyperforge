from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from ..models import HarnessConversation, HarnessEvent, HarnessMemory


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

    def iter_events(self, conversation_id: str) -> AsyncIterator[HarnessEvent]: ...

    async def remember(self, memory: HarnessMemory) -> None: ...

    async def recall(
        self,
        *,
        scope: str,
        query: str,
        limit: int = 20,
    ) -> list[HarnessMemory]: ...

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        query: str = "",
        limit: int = 100,
    ) -> list[HarnessMemory]: ...

    async def forget(self, memory_id: str, *, scope: str) -> None: ...
