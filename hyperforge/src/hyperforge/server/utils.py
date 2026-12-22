from __future__ import annotations

import asyncio
from typing import Any, Literal

import databases
from nucliadb_sdk.v2 import NucliaDBAsync

from hyperforge.db.agents import AgentManager
from hyperforge.db.harness_storage import (
    PostgresHarnessMemory,
    PostgresHarnessStorage,
)
from hyperforge.harness_sdk import (
    HarnessMemoryProtocol,
    HarnessStorageProtocol,
    InMemoryHarnessMemory,
    InMemoryHarnessStorage,
    NucliaDBHarnessMemory,
    NucliaDBHarnessStorage,
)
from hyperforge.models import MemoryConfig

ResolvedMemoryBackend = Literal["postgres", "nucliadb", "in_memory", "none"]

_MANAGED_PG_DATABASES: dict[str, databases.Database] = {}
_MANAGED_PG_LOCK = asyncio.Lock()
_FALLBACK_IN_MEMORY_STORES: dict[
    tuple[str, str], tuple[InMemoryHarnessStorage, InMemoryHarnessMemory]
] = {}


async def get_or_connect_postgres_database(dsn: str) -> databases.Database:
    """Return a shared, connected `databases.Database` pool for a custom DSN."""
    cleaned = dsn.strip()
    if not cleaned:
        raise ValueError("PostgreSQL DSN must not be blank")
    async with _MANAGED_PG_LOCK:
        db = _MANAGED_PG_DATABASES.get(cleaned)
        if db is None:
            db = databases.Database(cleaned)
            _MANAGED_PG_DATABASES[cleaned] = db
        if not db.is_connected:
            await db.connect()
        return db


async def close_managed_postgres_databases() -> None:
    """Disconnect any custom-DSN `databases.Database` pools opened at runtime."""
    async with _MANAGED_PG_LOCK:
        dbs = list(_MANAGED_PG_DATABASES.values())
        _MANAGED_PG_DATABASES.clear()
    for db in dbs:
        if db.is_connected:
            await db.disconnect()


def effective_memory_backend(
    *,
    settings: Any,
    agent_manager: Any,
    memory_config: MemoryConfig,
) -> ResolvedMemoryBackend:
    """Determine which concrete Harness memory/storage backend is active."""
    if memory_config.backend != "auto":
        return memory_config.backend

    if memory_config.postgres is not None:
        return "postgres"

    if (
        isinstance(agent_manager, AgentManager)
        or getattr(agent_manager, "database", None) is not None
    ):
        return "postgres"

    if getattr(settings, "postgresql_dsn", None) and memory_config.nucliadb is None:
        return "postgres"

    if memory_config.nucliadb is not None:
        return "nucliadb"

    if hasattr(agent_manager, "get_harness_storage") and hasattr(
        agent_manager, "get_harness_memory"
    ):
        return "in_memory"

    return "none"


async def resolve_session_backends(
    *,
    settings: Any,
    agent_manager: Any,
    account_id: str,
    agent_id: str,
    session_id: str,
    memory_config: MemoryConfig,
    fallback_nucliadb_client: NucliaDBAsync | None = None,
) -> tuple[HarnessStorageProtocol | None, HarnessMemoryProtocol | None]:
    """Resolve the unified Harness conversation storage and long-term memory backends."""
    if session_id == "ephemeral":
        return None, None

    backend = effective_memory_backend(
        settings=settings,
        agent_manager=agent_manager,
        memory_config=memory_config,
    )
    if backend == "none":
        return None, None

    if backend == "postgres":
        custom_dsn = (
            memory_config.postgres.dsn.strip()
            if memory_config.postgres and memory_config.postgres.dsn
            else ""
        )
        if custom_dsn:
            db = await get_or_connect_postgres_database(custom_dsn)
        elif (
            isinstance(agent_manager, AgentManager)
            or getattr(agent_manager, "database", None) is not None
        ):
            db = agent_manager.database
        elif getattr(settings, "postgresql_dsn", None):
            db = await get_or_connect_postgres_database(str(settings.postgresql_dsn))
        else:
            raise RuntimeError(
                "PostgreSQL memory backend selected, but no PostgreSQL database or DSN is configured"
            )
        return (
            PostgresHarnessStorage(db, account=account_id, agent_id=agent_id),
            PostgresHarnessMemory(db, account=account_id, agent_id=agent_id),
        )

    if backend == "nucliadb":
        ndb_cfg = memory_config.nucliadb
        if ndb_cfg is None:
            raise RuntimeError(
                "NucliaDB memory backend selected, but memory.nucliadb is not configured"
            )
        if ndb_cfg.internal:
            internal_url = getattr(settings, "internal_nucliadb_url", None)
            if internal_url:
                url = internal_url.format(component="writer")
                client = NucliaDBAsync(
                    url=url,
                    api_key=None,
                    headers={"X-NUCLIADB-ROLES": "WRITER;READER"},
                )
            elif fallback_nucliadb_client is not None:
                client = fallback_nucliadb_client
            elif ndb_cfg.url and "{component}" not in ndb_cfg.url:
                client = NucliaDBAsync(
                    url=ndb_cfg.url,
                    api_key=ndb_cfg.key,
                    headers={"X-NUCLIADB-ROLES": "WRITER;READER"}
                    if ndb_cfg.key is None
                    else None,
                )
            else:
                raise RuntimeError("Internal NucliaDB URL not configured")
        else:
            client = NucliaDBAsync(url=ndb_cfg.url, api_key=ndb_cfg.key)
        return (
            NucliaDBHarnessStorage(client, ndb_cfg.kbid),
            NucliaDBHarnessMemory(client, ndb_cfg.kbid),
        )

    # backend == "in_memory"
    if hasattr(agent_manager, "get_harness_storage") and hasattr(
        agent_manager, "get_harness_memory"
    ):
        return (
            agent_manager.get_harness_storage(account_id, agent_id),
            agent_manager.get_harness_memory(account_id, agent_id),
        )

    key = (account_id, agent_id)
    pair = _FALLBACK_IN_MEMORY_STORES.get(key)
    if pair is None:
        pair = (InMemoryHarnessStorage(), InMemoryHarnessMemory())
        _FALLBACK_IN_MEMORY_STORES[key] = pair
    return pair
