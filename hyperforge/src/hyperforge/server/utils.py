from typing import Any

from nucliadb_sdk.v2 import NucliaDBAsync

from hyperforge.db.agents import AgentManager
from hyperforge.db.harness_storage import (
    PostgresHarnessMemory,
    PostgresHarnessStorage,
)
from hyperforge.harness_sdk import (
    HarnessMemoryProtocol,
    HarnessStorageProtocol,
    NucliaDBHarnessMemory,
    NucliaDBHarnessStorage,
)
from hyperforge.models import MemoryConfig
from hyperforge.server.settings import Settings


def resolve_session_backends(
    *,
    settings: Settings,
    agent_manager: Any,
    account_id: str,
    agent_id: str,
    session_id: str,
    memory_config: MemoryConfig,
) -> tuple[HarnessStorageProtocol | None, HarnessMemoryProtocol | None]:
    """Resolve the unified Harness conversation storage and long-term memory backends."""
    if session_id == "ephemeral":
        return None, None

    if memory_config.nucliadb is not None:
        ndb_cfg = memory_config.nucliadb
        if ndb_cfg.internal:
            if not settings.internal_nucliadb_url:
                raise RuntimeError("Internal NucliaDB URL not configured")
            url = settings.internal_nucliadb_url.format(component="writer")
            client = NucliaDBAsync(
                url=url,
                api_key=None,
                headers={"X-NUCLIADB-ROLES": "WRITER;READER"},
            )
        else:
            client = NucliaDBAsync(url=ndb_cfg.url, api_key=ndb_cfg.key)
        return (
            NucliaDBHarnessStorage(client, ndb_cfg.kbid),
            NucliaDBHarnessMemory(client, ndb_cfg.kbid),
        )

    if isinstance(agent_manager, AgentManager):
        return (
            PostgresHarnessStorage(
                agent_manager.database,
                account=account_id,
                agent_id=agent_id,
            ),
            PostgresHarnessMemory(
                agent_manager.database,
                account=account_id,
                agent_id=agent_id,
            ),
        )

    if hasattr(agent_manager, "get_harness_storage") and hasattr(
        agent_manager, "get_harness_memory"
    ):
        return (
            agent_manager.get_harness_storage(account_id, agent_id),
            agent_manager.get_harness_memory(account_id, agent_id),
        )

    return None, None
