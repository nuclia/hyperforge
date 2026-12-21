from lru import LRU
from redis.asyncio import Redis


class Cache:
    async def get(self, key: str) -> str | None:
        raise NotImplementedError()

    async def set(self, key: str, value: str, expire: int):
        raise NotImplementedError()

    async def get_list(self, key: str) -> list[str] | None:
        raise NotImplementedError()

    async def append(self, key: str, values: list[str], limit: int, expire: int):
        raise NotImplementedError()


class NoCache(Cache):
    async def get(self, key: str) -> str | None:
        return None

    async def get_list(self, key: str) -> list[str] | None:
        return None

    async def set(self, key: str, value: str, expire: int):
        pass

    async def append(self, key: str, values: list[str], limit: int, expire: int):
        pass


class InMemoryCache(Cache):
    _store: LRU
    _list_store: LRU

    def __init__(self, size: int = 3000):
        self._store = LRU(size)
        self._list_store = LRU(size)

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def get_list(self, key: str) -> list[str] | None:
        return self._list_store.get(key)

    async def set(self, key: str, value: str, expire: int):
        self._store[key] = value

    async def append(self, key: str, values: list[str], limit: int, expire: int):
        if key not in self._list_store:
            self._list_store[key] = []
        self._list_store[key].extend(values)
        if len(self._list_store[key]) > limit:
            self._list_store[key] = self._list_store[key][-limit:]


class ValkeyCache(Cache):
    def __init__(self, client: Redis):
        self.client = client

    async def get(self, key: str) -> str | None:
        return await self.client.get(key)

    async def get_list(self, key: str) -> list[str] | None:
        items = await self.client.lrange(key, 0, -1)
        if len(items) == 0:
            if await self.client.exists(key):
                return []
            return None
        return items

    async def set(self, key: str, value: str, expire: int):
        await self.client.set(key, value, ex=expire)

    async def append(self, key: str, values: list[str], limit: int, expire: int):
        async with self.client.pipeline() as multi:
            await (
                multi.rpush(key, *values)
                .ltrim(key, -limit, -1)
                .expire(key, expire)
                .execute()
            )
