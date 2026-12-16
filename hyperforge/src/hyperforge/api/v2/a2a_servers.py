"""CRUD, AgentCard discovery, and JSON-RPC + SSE endpoints for A2A Servers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes.jsonrpc_dispatcher import JsonRpcDispatcher
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.types import a2a_pb2
from a2a.utils import TransportProtocol
from fastapi import APIRouter, Header, HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from hyperforge.a2a.card import build_a2a_server_card, build_a2a_server_skills
from hyperforge.a2a.context import A2AServerContext
from hyperforge.a2a.task_store import (
    A2ATaskStore,
    InMemoryA2ATaskStore,
    RedisA2ASDKTaskStore,
    RedisA2ATaskStore,
)
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import AccountRoles, AgentRole, StashRoles
from hyperforge.broker.redis import RedisBroker
from hyperforge.db import exceptions
from hyperforge.servers.models import (
    A2AServerCreate,
    A2AServerRecord,
    A2AServerSkill,
    A2AServerUpdate,
)

if TYPE_CHECKING:
    from hyperforge.a2a.executor import HyperforgeA2AExecutor

router = APIRouter()


async def _handle_store_errors(awaitable: Any) -> Any:
    try:
        return await awaitable
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except exceptions.ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except exceptions.InvalidTargetAgentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@dataclass
class _A2AServerRuntime:
    context: A2AServerContext
    executor: HyperforgeA2AExecutor
    request_handler: DefaultRequestHandler
    dispatcher: JsonRpcDispatcher
    agent_card: a2a_pb2.AgentCard


def _runtime_cache(app: Any) -> dict[tuple[str, str], _A2AServerRuntime]:
    cache = getattr(app, "_a2a_server_runtimes", None)
    if cache is None:
        cache = {}
        setattr(app, "_a2a_server_runtimes", cache)
    return cache


def _evict_a2a_runtime(app: Any, account: str, server_id: str) -> None:
    cache = getattr(app, "_a2a_server_runtimes", None)
    if isinstance(cache, dict):
        cache.pop((account, server_id), None)


async def _build_card_for_request(
    request: Request,
    account: str,
    record: A2AServerRecord,
):
    app = request.app
    skills = await build_a2a_server_skills(app.agent_manager, account, record)
    rpc_url = str(
        request.url_for("a2a_server_jsonrpc_handler", server_id=record.server_id)
    )
    return build_a2a_server_card(
        record,
        skills,
        interface_url=rpc_url,
        protocol_binding=TransportProtocol.JSONRPC,
        auth_enabled=False,
    )


async def _get_or_create_runtime(
    request: Request,
    account: str,
    record: A2AServerRecord,
) -> _A2AServerRuntime:
    app = request.app
    card = await _build_card_for_request(request, account, record)
    cache = _runtime_cache(app)
    key = (account, record.server_id)
    existing = cache.get(key)
    if existing is not None:
        existing.context.server_config = record
        existing.agent_card = card
        existing.request_handler._agent_card = card
        existing.request_handler.extended_agent_card = card
        return existing

    ttl_seconds = int(getattr(app.settings, "pubsub_stream_ttl_seconds", 300))
    pending_store: A2ATaskStore
    sdk_task_store: TaskStore
    if isinstance(app.broker, RedisBroker):
        prefix = f"hyperforge:a2a:server:{account}:{record.server_id}"
        pending_store = RedisA2ATaskStore(app.broker.client, prefix, ttl_seconds)
        owner = f"{account}:a2a_server:{record.server_id}"
        sdk_task_store = RedisA2ASDKTaskStore(
            app.broker.client,
            prefix,
            ttl_seconds,
            owner_resolver=lambda _ctx: owner,
        )
    else:
        pending_store = InMemoryA2ATaskStore()
        sdk_task_store = InMemoryTaskStore()

    from hyperforge.a2a.executor import HyperforgeA2AExecutor

    ctx = A2AServerContext(
        settings=app.settings,
        agent_manager=app.agent_manager,
        broker=app.broker,
        task_store=pending_store,
        server_config=record,
    )
    executor = HyperforgeA2AExecutor(ctx)
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=sdk_task_store,
        agent_card=card,
        extended_agent_card=card,
    )
    dispatcher = JsonRpcDispatcher(
        request_handler=request_handler,
        enable_v0_3_compat=True,
    )
    runtime = _A2AServerRuntime(
        context=ctx,
        executor=executor,
        request_handler=request_handler,
        dispatcher=dispatcher,
        agent_card=card,
    )
    cache[key] = runtime
    return runtime


# ---------------------------------------------------------------------------
# CRUD Routes
# ---------------------------------------------------------------------------


@router.get(
    "/api/v2/a2a-servers",
    description="List A2A Servers in Account",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def list_a2a_servers(
    request: Request,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[A2AServerRecord]:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(store.list_a2a_servers(x_stf_account))


@router.post(
    "/api/v2/a2a-servers",
    status_code=201,
    description="Create A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def create_a2a_server(
    request: Request,
    item: A2AServerCreate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(store.create_a2a_server(x_stf_account, item))


@router.get(
    "/api/v2/a2a-servers/{server_id}",
    description="Get A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def get_a2a_server(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(store.get_a2a_server(x_stf_account, server_id))


@router.put(
    "/api/v2/a2a-servers/{server_id}",
    description="Update A2A Server",
    tags=["A2A Servers"],
)
@router.patch(
    "/api/v2/a2a-servers/{server_id}",
    description="Patch A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_a2a_server(
    request: Request,
    server_id: str,
    item: A2AServerUpdate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.update_a2a_server(x_stf_account, server_id, item)
    )


@router.delete(
    "/api/v2/a2a-servers/{server_id}",
    description="Delete A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_a2a_server(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> dict[str, str]:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    await _handle_store_errors(store.delete_a2a_server(x_stf_account, server_id))
    _evict_a2a_runtime(request.app, x_stf_account, server_id)
    return {"status": "deleted", "server_id": server_id}


# Sub-resource routes: Skills (Agents enabled on the A2A Server)
@router.post(
    "/api/v2/a2a-servers/{server_id}/skills",
    description="Add or Replace Agent Skill on A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def add_a2a_server_skill(
    request: Request,
    server_id: str,
    item: A2AServerSkill,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.upsert_a2a_skill(x_stf_account, server_id, item)
    )


@router.put(
    "/api/v2/a2a-servers/{server_id}/skills/{skill_id}",
    description="Update Agent Skill on A2A Server",
    tags=["A2A Servers"],
)
@router.patch(
    "/api/v2/a2a-servers/{server_id}/skills/{skill_id}",
    description="Patch Agent Skill on A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_a2a_server_skill(
    request: Request,
    server_id: str,
    skill_id: str,
    item: A2AServerSkill,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    if item.id != skill_id:
        raise HTTPException(
            status_code=422,
            detail=f"Skill payload id {item.id!r} must match URL skill_id {skill_id!r}",
        )
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.upsert_a2a_skill(x_stf_account, server_id, item)
    )


@router.delete(
    "/api/v2/a2a-servers/{server_id}/skills/{skill_id}",
    description="Remove Agent Skill from A2A Server",
    tags=["A2A Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_a2a_server_skill(
    request: Request,
    server_id: str,
    skill_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> A2AServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.delete_a2a_skill(x_stf_account, server_id, skill_id)
    )


# ---------------------------------------------------------------------------
# Discovery & Consumption Routes
# ---------------------------------------------------------------------------


@router.get(
    "/api/v2/a2a-servers/{server_id}/.well-known/agent-card.json",
    description="Get A2A Server Agent Card (Well-Known)",
    tags=["A2A Servers"],
)
@router.get(
    "/api/v2/a2a-servers/{server_id}/card",
    description="Get A2A Server Agent Card",
    tags=["A2A Servers"],
)
@requires_one(
    [
        AgentRole.MEMBER,
        StashRoles.MEMBER,
        StashRoles.OWNER,
        AccountRoles.MEMBER,
        AccountRoles.OWNER,
    ]
)
async def get_a2a_server_card(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> JSONResponse:
    del x_stf_user, x_stf_account_type
    record = await _handle_store_errors(
        request.app.agent_manager.server_store.get_a2a_server(x_stf_account, server_id)
    )
    if not record.enabled:
        raise HTTPException(status_code=404, detail="A2A server is disabled")
    card = await _build_card_for_request(request, x_stf_account, record)
    if not card.skills:
        raise HTTPException(status_code=404, detail="A2A server has no enabled skills")
    return JSONResponse(agent_card_to_dict(card))


@router.post(
    "/api/v2/a2a-servers/{server_id}/a2a",
    name="a2a_server_jsonrpc_handler",
    description="A2A Server JSON-RPC 2.0 + SSE Consumption Endpoint",
    tags=["A2A Servers"],
)
@requires_one(
    [
        AgentRole.MEMBER,
        StashRoles.MEMBER,
        StashRoles.OWNER,
        AccountRoles.MEMBER,
        AccountRoles.OWNER,
    ]
)
async def a2a_server_jsonrpc_handler(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> Response:
    del x_stf_user, x_stf_account_type
    record = await _handle_store_errors(
        request.app.agent_manager.server_store.get_a2a_server(x_stf_account, server_id)
    )
    if not record.enabled:
        raise HTTPException(status_code=404, detail="A2A server is disabled")

    runtime = await _get_or_create_runtime(request, x_stf_account, record)
    if not runtime.agent_card.skills:
        raise HTTPException(status_code=404, detail="A2A server has no enabled skills")
    return await runtime.dispatcher.handle_requests(request)
