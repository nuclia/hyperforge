"""Storage-agnostic protocol for agent managers used by Hyperforge API, Server, and A2A."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from hyperforge.harness_sdk import HarnessMemoryProtocol, HarnessStorageProtocol
from hyperforge.harness_sdk.audit import HarnessAuditProtocol
from hyperforge.procedural.storage import ProceduralGraphStoreProtocol
from hyperforge.servers.store import ServerStoreProtocol

CONFIG_CACHE_KEY = "config:{account}:{agent_id}"


@runtime_checkable
class AgentManagerProtocol(Protocol):
    procedural_store: ProceduralGraphStoreProtocol
    audit_store: HarnessAuditProtocol
    server_store: ServerStoreProtocol

    async def initialize(self) -> None: ...

    async def finalize(self) -> None: ...

    def get_harness_storage(
        self, account: str, agent_id: str
    ) -> HarnessStorageProtocol: ...

    def get_harness_memory(
        self, account: str, agent_id: str
    ) -> HarnessMemoryProtocol: ...

    async def get_agent_config(
        self,
        account: str,
        agent_id: str,
        *,
        internal_nucliadb_url: str | None = None,
        default_memory: bool = False,
    ) -> Any: ...

    async def get_agent_config_basic(self, account: str, agent_id: str) -> Any: ...

    async def ensure_agent_exists(self, account: str, agent_id: str) -> None: ...

    async def get_sync_oauth_credentials(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        provider: str,
        sync_config_id: str,
    ) -> dict[str, str] | None: ...

    async def upsert_sync_oauth_credentials(
        self,
        *,
        account: str,
        user_id: str,
        agent_id: str,
        provider: str,
        sync_config_id: str,
        credentials: dict[str, str],
    ) -> None: ...
