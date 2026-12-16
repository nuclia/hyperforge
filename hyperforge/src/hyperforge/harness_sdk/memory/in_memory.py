from __future__ import annotations

from ..models import HarnessMemory


class InMemoryHarnessMemory:
    """Process-local memory intended for tests and ephemeral harnesses."""

    def __init__(self) -> None:
        self.memories: dict[str, HarnessMemory] = {}

    async def remember(self, memory: HarnessMemory) -> None:
        self.memories[memory.id] = memory.model_copy(deep=True)

    async def recall(
        self,
        *,
        scope: str,
        query: str,
        limit: int = 4,
    ) -> list[HarnessMemory]:
        needle = query.casefold().strip()
        values = [
            memory
            for memory in self.memories.values()
            if memory.scope == scope
            and (not needle or needle in memory.text.casefold())
        ]
        return [memory.model_copy(deep=True) for memory in values[-limit:]]

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        query: str = "",
        limit: int = 100,
    ) -> list[HarnessMemory]:
        needle = query.casefold().strip()
        values = [
            memory
            for memory in self.memories.values()
            if (scope is None or memory.scope == scope)
            and (not needle or needle in memory.text.casefold())
        ]
        return [memory.model_copy(deep=True) for memory in values[-max(1, limit) :]]

    async def forget(self, memory_id: str, *, scope: str) -> None:
        memory = self.memories.get(memory_id)
        if memory is not None and memory.scope == scope:
            del self.memories[memory_id]
