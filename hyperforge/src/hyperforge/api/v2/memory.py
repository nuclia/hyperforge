"""REST API v2 endpoints for Harness conversations, event traces, memories, runtime sessions, and code validation."""

from __future__ import annotations

import ast
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from hyperforge.agent_configurations import validate_agent_code
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import StashRoles
from hyperforge.api.request import Request
from hyperforge.db import exceptions
from hyperforge.db.agents import AgentManager
from hyperforge.harness_sdk import (
    HarnessConversation,
    HarnessEvent,
    HarnessEventPage,
    HarnessEventType,
    HarnessMemory,
    HarnessMemoryProtocol,
    HarnessStorageProtocol,
)
from hyperforge.models import (
    MemoryBackend,
    MemoryConfig,
    NucliaDBMemoryConfig,
    PostgresMemoryConfig,
)
from hyperforge.server.utils import (
    ResolvedMemoryBackend,
    effective_memory_backend,
    resolve_session_backends,
)

router = APIRouter()


class ValidateAgentCodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str


class ValidateAgentCodeResponse(BaseModel):
    valid: bool
    error: str | None = None
    calls: list[str] = Field(default_factory=list)
    uses_parallel: bool = False
    uses_output: bool = False
    uses_emit_step: bool = False


class CreateHarnessMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: str = Field(default="global", min_length=1)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RuntimeInteractionSnapshot(BaseModel):
    question_uuid: str
    question: str
    final_answer: str | None = None
    is_answered: bool = False
    started_at: str
    usage: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = Field(default_factory=list)
    contexts: list[dict[str, Any]] = Field(default_factory=list)
    citations: dict[str, Any] | None = None
    answer_urls: list[str] = Field(default_factory=list)
    future_questions: list[str] = Field(default_factory=list)


class RuntimeSessionSummary(BaseModel):
    session_id: str
    agent_id: str
    title: str = ""
    category: str = "default"
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_datetime: str
    updated_datetime: str


class RuntimeSessionSnapshot(BaseModel):
    session_id: str
    agent_id: str
    title: str = ""
    created_datetime: str | None = None
    updated_datetime: str | None = None
    user_info: dict[str, str] = Field(default_factory=dict)
    rules: list[Any] = Field(default_factory=list)
    qa_history: list[dict[str, str]] = Field(default_factory=list)
    interactions: list[RuntimeInteractionSnapshot] = Field(default_factory=list)


class PostgresMemorySummary(BaseModel):
    has_custom_dsn: bool = False


class NucliaDBMemorySummary(BaseModel):
    url: str
    kbid: str
    internal: bool = True
    has_key: bool = False


class MemoryBackendStatusResponse(BaseModel):
    backend: MemoryBackend
    active_backend: ResolvedMemoryBackend
    postgres_available: bool
    postgres: PostgresMemorySummary | None = None
    nucliadb: NucliaDBMemorySummary | None = None


async def _get_agent_memory_config(
    request: Request, account: str, agent_id: str
) -> MemoryConfig:
    agent_manager = request.app.agent_manager
    settings = request.app.settings
    if agent_manager is None:
        return MemoryConfig()
    internal_ndb = settings.internal_nucliadb_url if settings is not None else None
    return await agent_manager.get_memory(
        account, agent_id, internal_nucliadb_url=internal_ndb
    )


def _build_memory_status(
    request: Request, memory_config: MemoryConfig
) -> MemoryBackendStatusResponse:
    agent_manager = request.app.agent_manager
    settings = request.app.settings
    active = effective_memory_backend(
        settings=settings,
        agent_manager=agent_manager,
        memory_config=memory_config,
    )
    has_custom_dsn = bool(memory_config.postgres and memory_config.postgres.dsn)
    pg_available = bool(
        isinstance(agent_manager, AgentManager)
        or (settings is not None and settings.postgresql_dsn)
        or has_custom_dsn
    )
    pg_summary = (
        PostgresMemorySummary(has_custom_dsn=has_custom_dsn)
        if memory_config.postgres is not None
        else None
    )
    ndb_summary = (
        NucliaDBMemorySummary(
            url=memory_config.nucliadb.url,
            kbid=memory_config.nucliadb.kbid,
            internal=memory_config.nucliadb.internal,
            has_key=bool(memory_config.nucliadb.key),
        )
        if memory_config.nucliadb is not None
        else None
    )
    return MemoryBackendStatusResponse(
        backend=memory_config.backend,
        active_backend=active,
        postgres_available=pg_available,
        postgres=pg_summary,
        nucliadb=ndb_summary,
    )


async def _resolve_harness_storage(
    request: Request, account: str, agent_id: str
) -> HarnessStorageProtocol | None:
    agent_manager = request.app.agent_manager
    if agent_manager is None:
        return None
    memory_config = await _get_agent_memory_config(request, account, agent_id)
    storage, _ = await resolve_session_backends(
        settings=request.app.settings,
        agent_manager=agent_manager,
        account_id=account,
        agent_id=agent_id,
        session_id="inspector",
        memory_config=memory_config,
        fallback_nucliadb_client=request.app.arag_writer,
    )
    return storage


async def _resolve_harness_memory(
    request: Request, account: str, agent_id: str
) -> HarnessMemoryProtocol | None:
    agent_manager = request.app.agent_manager
    if agent_manager is None:
        return None
    memory_config = await _get_agent_memory_config(request, account, agent_id)
    _, memory = await resolve_session_backends(
        settings=request.app.settings,
        agent_manager=agent_manager,
        account_id=account,
        agent_id=agent_id,
        session_id="inspector",
        memory_config=memory_config,
        fallback_nucliadb_client=request.app.arag_writer,
    )
    return memory


async def _ensure_agent(request: Request, account: str, agent_id: str) -> None:
    agent_manager = request.app.agent_manager
    if agent_manager is None:
        return
    try:
        await agent_manager.get_agent_config_basic(account, agent_id)
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/api/v2/agents/validate-code",
    status_code=200,
    description="Validate Code Mode Python agent code with RestrictedPython and AST analysis",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER, StashRoles.CONTRIBUTOR, StashRoles.MEMBER])
async def post_validate_agent_code(
    request: Request,
    item: ValidateAgentCodeRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ValidateAgentCodeResponse:
    del request, x_stf_user, x_stf_account, x_stf_account_type
    try:
        validate_agent_code(item.code)
    except ValueError as exc:
        return ValidateAgentCodeResponse(valid=False, error=str(exc))

    tree = ast.parse(item.code, filename="<agent-code>", mode="exec")
    calls: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn not in calls:
                calls.append(fn)
            if fn == "call" and node.args and isinstance(node.args[0], ast.Name):
                target_fn = node.args[0].id
                if target_fn not in calls:
                    calls.append(target_fn)
    return ValidateAgentCodeResponse(
        valid=True,
        calls=calls,
        uses_parallel="parallel" in calls,
        uses_output="output" in calls,
        uses_emit_step="emit_step" in calls,
    )


@router.get(
    "/api/v2/agent/{agent_id}/memory",
    status_code=200,
    description="Get configured and active Harness memory/storage backend for an agent",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def get_agent_memory(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MemoryBackendStatusResponse:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    mem_cfg = await _get_agent_memory_config(request, x_stf_account, agent_id)
    return _build_memory_status(request, mem_cfg)


@router.put(
    "/api/v2/agent/{agent_id}/memory",
    status_code=200,
    description="Configure the Harness memory/storage backend (PostgreSQL, NucliaDB, In-Memory, or None)",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def put_agent_memory(
    request: Request,
    agent_id: str,
    item: MemoryConfig,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MemoryBackendStatusResponse:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    agent_manager = request.app.agent_manager
    if agent_manager is None:
        raise HTTPException(
            status_code=501, detail="Agent memory configuration is not mutable"
        )

    existing = await _get_agent_memory_config(request, x_stf_account, agent_id)
    updated_pg = item.postgres
    if (
        updated_pg is not None
        and not updated_pg.dsn
        and existing.postgres is not None
        and existing.postgres.dsn
    ):
        updated_pg = PostgresMemoryConfig(dsn=existing.postgres.dsn)

    updated_ndb = item.nucliadb
    if (
        updated_ndb is not None
        and not updated_ndb.key
        and existing.nucliadb is not None
        and existing.nucliadb.key
    ):
        updated_ndb = NucliaDBMemoryConfig(
            url=updated_ndb.url,
            kbid=updated_ndb.kbid,
            internal=updated_ndb.internal,
            key=existing.nucliadb.key,
        )

    merged = MemoryConfig(
        backend=item.backend,
        postgres=updated_pg,
        nucliadb=updated_ndb,
    )
    await agent_manager.set_memory(
        agent_id=agent_id, account=x_stf_account, memory=merged
    )
    return _build_memory_status(request, merged)


def _extract_tool_contexts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_res = payload.get("result")
    if not isinstance(raw_res, dict):
        return []
    unwrapped = raw_res.get("value", raw_res)
    if not isinstance(unwrapped, dict):
        return []
    contexts = unwrapped.get("contexts")
    if not isinstance(contexts, list):
        return []
    return [item for item in contexts if isinstance(item, dict)]


def _apply_event_to_turn(
    ev: HarnessEvent, current_turn: RuntimeInteractionSnapshot
) -> dict[str, str] | None:
    if ev.type == HarnessEventType.TOOL_COMPLETED:
        tool_name = str(ev.payload.get("tool", "tool"))
        current_turn.contexts.extend(_extract_tool_contexts(ev.payload))
        current_turn.steps.append(
            {
                "module": "harness_tool",
                "title": f"Tool: {tool_name}",
                "agent_path": f"/harness/tool/{tool_name}",
                "timeit": float(ev.payload.get("duration_ms", 0.0)) / 1000.0,
            }
        )
        return None

    if ev.type == HarnessEventType.WORKFLOW_STEP:
        current_turn.steps.append(
            {
                "module": str(ev.payload.get("module", "workflow")),
                "title": str(ev.payload.get("title", "Workflow step")),
                "agent_path": str(ev.payload.get("agent_path", "/harness/workflow")),
                "timeit": float(ev.payload.get("timeit", 0.0)),
                "value": ev.payload.get("value"),
                "reason": ev.payload.get("reason"),
            }
        )
        raw_rel = ev.payload.get("related_questions")
        if isinstance(raw_rel, list):
            seen = set(current_turn.future_questions)
            current_turn.future_questions.extend(
                q for q in raw_rel if isinstance(q, str) and q not in seen
            )
        return None

    if ev.type == HarnessEventType.TURN_COMPLETED:
        final_text = str(ev.payload.get("text", ""))
        current_turn.final_answer = final_text
        current_turn.is_answered = bool(ev.payload.get("is_answered", bool(final_text)))
        raw_usage = ev.payload.get("usage")
        if isinstance(raw_usage, dict):
            current_turn.usage = raw_usage
        raw_citations = ev.payload.get("citations")
        if isinstance(raw_citations, dict):
            current_turn.citations = raw_citations
        return {"question": current_turn.question, "answer": final_text}

    return None


async def _build_session_snapshot(
    agent_id: str,
    conv: HarnessConversation,
    storage: HarnessStorageProtocol,
) -> RuntimeSessionSnapshot:
    qa_list: list[dict[str, str]] = []
    interactions: list[RuntimeInteractionSnapshot] = []
    current_turn: RuntimeInteractionSnapshot | None = None

    async for ev in storage.iter_events(conv.id):
        if ev.type == HarnessEventType.TURN_STARTED:
            current_turn = RuntimeInteractionSnapshot(
                question_uuid=ev.turn_id or ev.id,
                question=str(ev.payload.get("prompt", "")),
                started_at=ev.created_datetime.isoformat(),
            )
            interactions.append(current_turn)
        elif current_turn is not None:
            qa = _apply_event_to_turn(ev, current_turn)
            if qa is not None:
                qa_list.append(qa)

    return RuntimeSessionSnapshot(
        session_id=conv.id,
        agent_id=agent_id,
        title=conv.title,
        created_datetime=conv.created_datetime.isoformat(),
        updated_datetime=conv.updated_datetime.isoformat(),
        qa_history=qa_list,
        interactions=interactions,
    )


@router.get(
    "/api/v2/agent/{agent_id}/harness/conversations",
    status_code=200,
    description="List persisted Harness conversations for an agent",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def list_harness_conversations(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[HarnessConversation]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        return []
    return await storage.list_conversations(limit=limit)


@router.get(
    "/api/v2/agent/{agent_id}/harness/conversations/{conversation_id}",
    status_code=200,
    description="Get metadata for a single persisted Harness conversation",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def get_harness_conversation(
    request: Request,
    agent_id: str,
    conversation_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> HarnessConversation:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv = await storage.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.get(
    "/api/v2/agent/{agent_id}/harness/conversations/{conversation_id}/turns",
    status_code=200,
    description="Get reconstructed Q&A history, contexts, steps, and usage for a single conversation",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def get_harness_conversation_turns(
    request: Request,
    agent_id: str,
    conversation_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> RuntimeSessionSnapshot:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv = await storage.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await _build_session_snapshot(agent_id, conv, storage)


@router.get(
    "/api/v2/agent/{agent_id}/harness/conversations/{conversation_id}/events",
    status_code=200,
    description="List ordered Harness events for a conversation with limit and cursor pointer pagination",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def list_harness_conversation_events(
    request: Request,
    agent_id: str,
    conversation_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    limit: Annotated[
        int, Query(ge=1, le=500, description="Maximum number of events to return")
    ] = 100,
    pointer: Annotated[
        str | None,
        Query(
            description="Event ID pointer (`next_pointer` from the previous page) to fetch subsequent events"
        ),
    ] = None,
) -> HarnessEventPage:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        return HarnessEventPage()
    return await storage.list_events(conversation_id, limit=limit, pointer=pointer)


@router.get(
    "/api/v2/agent/{agent_id}/harness/memories",
    status_code=200,
    description="List or search long-term Harness memories",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def list_harness_memories(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    scope: Annotated[str | None, Query()] = None,
    query: Annotated[str, Query()] = "",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[HarnessMemory]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    memory = await _resolve_harness_memory(request, x_stf_account, agent_id)
    if memory is None:
        return []
    return await memory.list_memories(scope=scope or None, query=query, limit=limit)


@router.post(
    "/api/v2/agent/{agent_id}/harness/memories",
    status_code=200,
    description="Create a long-term Harness memory entry",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def create_harness_memory(
    request: Request,
    agent_id: str,
    item: CreateHarnessMemoryRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> HarnessMemory:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    memory = await _resolve_harness_memory(request, x_stf_account, agent_id)
    if memory is None:
        raise HTTPException(status_code=501, detail="Harness memory not available")
    entry = HarnessMemory(
        id=uuid.uuid4().hex,
        scope=item.scope.strip(),
        text=item.text,
        metadata=item.metadata,
    )
    await memory.remember(entry)
    return entry


@router.delete(
    "/api/v2/agent/{agent_id}/harness/memories/{memory_id}",
    status_code=200,
    description="Delete a long-term Harness memory entry",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def delete_harness_memory(
    request: Request,
    agent_id: str,
    memory_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    scope: Annotated[str, Query(min_length=1)],
) -> dict[str, str]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    memory = await _resolve_harness_memory(request, x_stf_account, agent_id)
    if memory is None:
        raise HTTPException(status_code=501, detail="Harness memory not available")
    await memory.forget(memory_id, scope=scope)
    return {"status": "deleted", "id": memory_id}


@router.get(
    "/api/v2/agent/{agent_id}/runtime/sessions",
    status_code=200,
    description="List persisted Harness sessions (lightweight metadata without loading turn events)",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def list_runtime_sessions(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[RuntimeSessionSummary]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        return []

    conversations = await storage.list_conversations(limit=limit)
    return [
        RuntimeSessionSummary(
            session_id=conv.id,
            agent_id=agent_id,
            title=conv.title,
            category=conv.category,
            tags=list(conv.tags),
            metadata=dict(conv.metadata),
            created_datetime=conv.created_datetime.isoformat(),
            updated_datetime=conv.updated_datetime.isoformat(),
        )
        for conv in conversations
    ]


@router.get(
    "/api/v2/agent/{agent_id}/runtime/sessions/{session_id}",
    status_code=200,
    description="Inspect a single persisted Harness session's Q&A history, contexts, steps, and usage",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def get_runtime_session(
    request: Request,
    agent_id: str,
    session_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> RuntimeSessionSnapshot:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = await _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        raise HTTPException(status_code=404, detail="Session not found")
    conv = await storage.get_conversation(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return await _build_session_snapshot(agent_id, conv, storage)
