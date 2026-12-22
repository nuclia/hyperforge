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
        assert any(s["session_id"] == session_id for s in sessions)

        detail_resp = await client.get(
            f"/api/v2/agent/{_AGENT_ID}/runtime/sessions/{session_id}"
        )
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["qa_history"] == [
            {"question": "First question", "answer": "Ans(0): First question"},
            {"question": "Second question", "answer": "Ans(2): Second question"},
        ]


async def test_agent_memory_v2_api_get_and_put_preserves_and_redacts_postgres_dsn(
    standalone_client: AsyncClient,
):
    get_resp = await standalone_client.get(f"/api/v2/agent/{_AGENT_ID}/memory")
    assert get_resp.status_code == 200
    initial = get_resp.json()
    assert initial["backend"] == "auto"
    assert initial["active_backend"] == "in_memory"

    # Configure PostgreSQL backend with custom DSN -> response redacts raw DSN
    put_pg = await standalone_client.put(
        f"/api/v2/agent/{_AGENT_ID}/memory",
        json={
            "backend": "postgres",
            "postgres": {"dsn": "postgresql+asyncpg://u:secret-pw@localhost:5432/db"},
        },
    )
    assert put_pg.status_code == 200
    pg_body = put_pg.json()
    assert pg_body["backend"] == "postgres"
    assert pg_body["active_backend"] == "postgres"
    assert pg_body["postgres"] == {"has_custom_dsn": True}
    assert "secret-pw" not in put_pg.text

    # Updating with blank dsn preserves existing secret DSN
    put_pg_keep = await standalone_client.put(
        f"/api/v2/agent/{_AGENT_ID}/memory",
        json={"backend": "postgres", "postgres": {"dsn": None}},
    )
    assert put_pg_keep.status_code == 200
    assert put_pg_keep.json()["postgres"] == {"has_custom_dsn": True}
