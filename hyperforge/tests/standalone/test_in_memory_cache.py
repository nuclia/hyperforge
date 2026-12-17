from pathlib import Path

import pytest
from httpx import AsyncClient
from httpx._transports.asgi import ASGITransport

from hyperforge.api.models import InteractionRequest
from hyperforge.harness_sdk import InMemoryHarnessStorage
from hyperforge.server.cache import InMemoryCache
from hyperforge.standalone.app import StandaloneApplication
from hyperforge.standalone.config import StandaloneConfig
from hyperforge.standalone.const import STANDALONE_ACCOUNT
from hyperforge.standalone.settings import StandaloneSettings

pytestmark = pytest.mark.asyncio

_AGENT_ID = "mem-test-agent"


@pytest.fixture
def local_agents_config(load_agents):
    return StandaloneConfig.validate_python(
        {
            _AGENT_ID: {
                "title": "Memory Test Agent",
                "execution_mode": "code",
                "code": (
                    "hist_len = len(agent_context.get('history', []))\n"
                    "q = agent_context['question']\n"
                    "output({'answer': f'Ans({hist_len}): {q}', 'is_answered': True})"
                ),
            }
        }
    )


_STANDALONE_SETTINGS = StandaloneSettings(
    agents_config=Path("/dev/null"),
)


@pytest.fixture
def standalone_app(load_agents, local_agents_config):
    return StandaloneApplication(local_agents_config, _STANDALONE_SETTINGS)


@pytest.fixture
async def standalone_client(load_agents, standalone_app: StandaloneApplication):
    async with (
        standalone_app.router.lifespan_context(standalone_app),
        AsyncClient(
            transport=ASGITransport(app=standalone_app),
            base_url="http://test",
        ) as client,
    ):
        yield client


async def test_in_memory_cache_get_missing_key():
    cache = InMemoryCache()
    assert await cache.get("no-such-key") is None
    assert await cache.get_list("no-such-key") is None
    await cache.set("k1", "hello", expire=60)
    assert await cache.get("k1") == "hello"
    await cache.set("k1", "second", expire=60)
    assert await cache.get("k1") == "second"
    await cache.append("lst", ["a", "b"], limit=10, expire=60)
    result = await cache.get_list("lst")
    assert result == ["a", "b"]


async def test_in_memory_cache_append_extends_existing_list():
    cache = InMemoryCache()
    await cache.append("lst", ["a"], limit=10, expire=60)
    await cache.append("lst", ["b", "c"], limit=10, expire=60)
    assert await cache.get_list("lst") == ["a", "b", "c"]


async def test_standalone_app_uses_in_memory_cache_without_redis(
    standalone_client: AsyncClient,
    standalone_app: StandaloneApplication,
):
    """When broker_redis_dsn is not configured, StandaloneApplication wires InMemoryCache and InMemoryHarnessStorage."""
    assert isinstance(standalone_app.session_manager.cache, InMemoryCache)
    storage = standalone_app.agent_manager.get_harness_storage(
        STANDALONE_ACCOUNT, _AGENT_ID
    )
    assert isinstance(storage, InMemoryHarnessStorage)


async def test_standalone_session_persists_turns_in_harness_storage(
    standalone_app: StandaloneApplication,
):
    """Answering questions in a named session persists turns in unified HarnessStorage and surfaces via /runtime/sessions."""
    async with (
        standalone_app.router.lifespan_context(standalone_app),
        AsyncClient(
            transport=ASGITransport(app=standalone_app),
            base_url="http://test",
        ) as client,
    ):
        session_id = "harness-session-check"

        for q_text in ("First question", "Second question"):
            async with client.stream(
                "POST",
                f"/api/v2/agent/{_AGENT_ID}/session/{session_id}",
                json=InteractionRequest(question=q_text).model_dump(),
                timeout=30,
            ) as resp:
                assert resp.status_code == 200
                async for _ in resp.aiter_lines():
                    pass

        runtime_resp = await client.get(f"/api/v2/agent/{_AGENT_ID}/runtime/sessions")
        assert runtime_resp.status_code == 200
        sessions = runtime_resp.json()
        matching = next(s for s in sessions if s["session_id"] == session_id)
        assert matching["qa_history"] == [
            {"question": "First question", "answer": "Ans(0): First question"},
            {"question": "Second question", "answer": "Ans(2): Second question"},
        ]
