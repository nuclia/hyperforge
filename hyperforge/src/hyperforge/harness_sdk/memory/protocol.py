from __future__ import annotations

from typing import Protocol

from ..models import HarnessMemory


class HarnessMemoryProtocol(Protocol):
    """Long-term memory, independent of conversation/event storage."""

    async def remember(self, memory: HarnessMemory) -> None: ...

    async def recall(
        self,
        *,
        scope: str,
        query: str,
        limit: int = 4,
    ) -> list[HarnessMemory]: ...

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        query: str = "",
        limit: int = 100,
    ) -> list[HarnessMemory]: ...

    async def forget(self, memory_id: str, *, scope: str) -> None: ...
