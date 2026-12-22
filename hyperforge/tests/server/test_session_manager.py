from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hyperforge.db.agents import AgentManager
from hyperforge.db.settings import DataManagerSettings
from hyperforge.harness_sdk import (
    InMemoryHarnessMemory,
    InMemoryHarnessStorage,
    NucliaDBHarnessMemory,
    NucliaDBHarnessStorage,
    PostgresHarnessMemory,
    PostgresHarnessStorage,
)
from hyperforge.interaction import AnswerOperation
from hyperforge.memory import (
    PostgresHarnessMemory as MemoryPkgPostgresMemory,
)
from hyperforge.memory import (
    PostgresHarnessStorage as MemoryPkgPostgresStorage,
)
from hyperforge.models import (
    MemoryConfig,
    NucliaDBMemoryConfig,
    PostgresMemoryConfig,
)
from hyperforge.pubsub import StartInteraction
from hyperforge.server.session import SessionManager
from hyperforge.server.utils import resolve_session_backends


def test_postgres_memory_and_storage_exported_from_sdk_and_memory_packages():
    assert MemoryPkgPostgresStorage is PostgresHarnessStorage
    assert MemoryPkgPostgresMemory is PostgresHarnessMemory


@pytest.mark.asyncio
async def test_hosted_agent_manager_defaults_to_postgres_even_with_legacy_nucliadb_config():
    """Hosted AgentManager preserves PostgresHarnessStorage + PostgresHarnessMemory by default (`backend='auto'`),
    even when `memory.nucliadb` is populated for `/sessions` KB resources."""
    fake_db = MagicMock()
    agent_mgr = AgentManager(
        database=fake_db,
        settings=DataManagerSettings(
            postgresql_dsn="postgresql+asyncpg://localhost/db"
        ),
    )
    mem_cfg = MemoryConfig(
        nucliadb=NucliaDBMemoryConfig(
            url="http://nucliadb.internal", kbid="kb-123", internal=True
        )
    )

    storage, memory = await resolve_session_backends(
        settings=SimpleNamespace(internal_nucliadb_url="http://{component}.nucliadb"),
        agent_manager=agent_mgr,
        account_id="acct-1",
        agent_id="agent-1",
        session_id="sess-1",
        memory_config=mem_cfg,
    )

    assert isinstance(storage, PostgresHarnessStorage)
    assert isinstance(memory, PostgresHarnessMemory)
    assert storage.database is fake_db
    assert memory.database is fake_db
    assert storage.account == "acct-1"
    assert storage.agent_id == "agent-1"


@pytest.mark.asyncio
async def test_hosted_agent_manager_honors_explicit_nucliadb_or_in_memory_backend():
    fake_db = MagicMock()
    agent_mgr = AgentManager(
        database=fake_db,
        settings=DataManagerSettings(
            postgresql_dsn="postgresql+asyncpg://localhost/db"
        ),
    )

    ndb_storage, ndb_memory = await resolve_session_backends(
        settings=SimpleNamespace(internal_nucliadb_url=None),
        agent_manager=agent_mgr,
        account_id="acct-1",
        agent_id="agent-1",
        session_id="sess-1",
        memory_config=MemoryConfig(
            backend="nucliadb",
            nucliadb=NucliaDBMemoryConfig(
                url="https://europe-1.nuclia.cloud/api",
                kbid="kb-123",
                key="secret",
                internal=False,
            ),
        ),
    )
    assert isinstance(ndb_storage, NucliaDBHarnessStorage)
    assert isinstance(ndb_memory, NucliaDBHarnessMemory)

    inmem_storage, inmem_memory = await resolve_session_backends(
        settings=SimpleNamespace(internal_nucliadb_url=None),
        agent_manager=agent_mgr,
        account_id="acct-1",
        agent_id="agent-1",
        session_id="sess-1",
        memory_config=MemoryConfig(backend="in_memory"),
    )
    assert isinstance(inmem_storage, InMemoryHarnessStorage)
    assert isinstance(inmem_memory, InMemoryHarnessMemory)


@pytest.mark.asyncio
async def test_standalone_postgres_memory_config_uses_managed_database_pool():
    fake_db = MagicMock(is_connected=True)
    with patch(
        "hyperforge.server.utils.get_or_connect_postgres_database",
        new_callable=AsyncMock,
        return_value=fake_db,
    ) as mock_pool:
        storage, memory = await resolve_session_backends(
            settings=SimpleNamespace(postgresql_dsn=None),
            agent_manager=SimpleNamespace(),
            account_id="standalone",
            agent_id="agent-pg",
            session_id="sess-pg",
            memory_config=MemoryConfig(
                backend="postgres",
                postgres=PostgresMemoryConfig(
                    dsn="postgresql+asyncpg://user:pass@localhost:5432/hyperforge"
                ),
            ),
        )

    mock_pool.assert_awaited_once_with(
        "postgresql+asyncpg://user:pass@localhost:5432/hyperforge"
    )
    assert isinstance(storage, PostgresHarnessStorage)
    assert isinstance(memory, PostgresHarnessMemory)
    assert storage.database is fake_db


@pytest.mark.asyncio
async def test_ephemeral_session_uses_no_persistent_harness_storage():
    manager = SessionManager(
        settings=SimpleNamespace(
            answers_subject="arag.{account}.{agent_id}.{config_id}.{session}.{question}.answer",
            internal_nucliadb_url="",
            internal_nua_api="",
            internal_nua=False,
            local_openai=None,
            external_nua_api_key=None,
            standalone=False,
            allow_private_network_endpoints=False,
        ),
        broker=None,  # type: ignore[arg-type]
        agent_manager=SimpleNamespace(get_agent_config=AsyncMock()),
        cache=None,
    )
    manager.agent_manager.get_agent_config.return_value = SimpleNamespace(
        memory=MemoryConfig(),
        rules=SimpleNamespace(rules=[]),
    )

    task = MagicMock()
    message = StartInteraction(
        account="account",
        agent_id="agent",
        session="ephemeral",
        question_id="question-id",
        question="question",
    )

    with (
        patch(
            "hyperforge.server.session.get_state",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(),
        ) as mocked_get_state,
        patch.object(manager, "answer", new=MagicMock(return_value=object())),
        patch("hyperforge.server.session.asyncio.create_task", return_value=task),
    ):
        await manager.activate(message)

    mocked_get_state.assert_awaited_once()
    assert mocked_get_state.await_args.kwargs["storage"] is None
    assert mocked_get_state.await_args.kwargs["harness_memory"] is None


@pytest.mark.asyncio
async def test_activate_reports_sanitized_failure():
    manager = SessionManager(
        settings=SimpleNamespace(
            answers_subject="arag.{account}.{agent_id}.{config_id}.{session}.{question}.answer",
            internal_nucliadb_url="",
        ),
        broker=None,  # type: ignore[arg-type]
        agent_manager=SimpleNamespace(
            get_agent_config=AsyncMock(
                side_effect=RuntimeError("password=hunter2 invalid configuration")
            )
        ),
        cache=None,
    )
    manager.callback = AsyncMock()
    manager.send_message = AsyncMock()
    message = StartInteraction(
        account="account",
        agent_id="agent",
        session="session",
        question_id="question-id",
        question="question",
    )

    await manager.activate(message)

    manager.callback.assert_awaited_once()
    answer = manager.callback.await_args.args[1]
    assert answer.operation == AnswerOperation.ERROR
    assert answer.exception is not None
    assert "hunter2" not in answer.exception.detail
