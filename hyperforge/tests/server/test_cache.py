from hyperforge.server.cache import NoCache, ValkeyCache


async def test_noop_cache():
    c = NoCache()

    assert await c.get("k1") is None
    await c.set("k1", "v1", expire=60)
    assert await c.get("k1") is None

    assert await c.get_list("l1") is None
    await c.append("l1", ["a"], limit=10, expire=60)
    assert await c.get_list("l1") is None


async def test_valkey_cache(valkey_cache: ValkeyCache):
    assert await valkey_cache.get_list("kbid:session") is None
    await valkey_cache.append("kbid:session", ["?->!"], limit=20, expire=3600)
    assert await valkey_cache.get_list("kbid:session") == ["?->!"]
