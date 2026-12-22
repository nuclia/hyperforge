from __future__ import annotations

from abc import ABCMeta
from typing import TYPE_CHECKING, Any, cast

from fastapi import FastAPI, HTTPException
from nucliadb_sdk.v2.sdk import NucliaDBAsync
from starlette.requests import Request as BaseRequest

if TYPE_CHECKING:
    from hyperforge.api.mcp_server_pool import MCPServerPool
    from hyperforge.api.mcp_sessions import MCPSessionStore
    from hyperforge.api.settings import Settings as ApiSettings
    from hyperforge.broker import Broker
    from hyperforge.db.agents import AgentManager
    from hyperforge.server.settings import Settings as ServerSettings
    from hyperforge.standalone.agent import StaticAgentManager
    from hyperforge.standalone.settings import StandaloneSettings


class HyperforgeApplication(FastAPI):
    """Base FastAPI application declaring shared Hyperforge runtime attributes."""

    settings: ApiSettings | ServerSettings
    agent_manager: AgentManager | StaticAgentManager
    mcp_server_pool: MCPServerPool | None = None
    mcp_sessions: MCPSessionStore | None = None
    arag_search: NucliaDBAsync | None = None
    arag_writer: NucliaDBAsync | None = None
    arag_reader: NucliaDBAsync | None = None
    broker: Broker
    _agents_cfg: dict[str, Any]
    _standalone_settings: StandaloneSettings | None = None
    _a2a_server_runtimes: dict[tuple[str, str], Any]

    if not TYPE_CHECKING:
        settings = None
        agent_manager = None
        broker = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._agents_cfg = {}
        self._a2a_server_runtimes = {}

    @property
    def mcp_settings(self) -> ApiSettings | StandaloneSettings:
        raise NotImplementedError


class _RequestMeta(ABCMeta):
    def __instancecheck__(cls, instance: object) -> bool:
        return isinstance(instance, BaseRequest)


class Request(BaseRequest, metaclass=_RequestMeta):
    """Typed Hyperforge Request whose `.app` is a `HyperforgeApplication`."""

    @property
    def app(self) -> HyperforgeApplication:
        return cast(HyperforgeApplication, self.scope["app"])


def require_agent_manager(request: Request) -> AgentManager:
    """Return the database-backed `AgentManager` from `request.app`."""
    from hyperforge.db.agents import AgentManager

    manager = request.app.agent_manager
    if not isinstance(manager, AgentManager):
        raise HTTPException(
            status_code=501, detail="Database-backed AgentManager is required"
        )
    return manager
