"""REST API v2 endpoints for Harness conversations, event traces, memories, runtime sessions, and code validation."""

from __future__ import annotations

import ast
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request

from hyperforge.api.authentication import requires_one
from hyperforge.api.models import StashRoles
from hyperforge.db import exceptions
from hyperforge.db.agents import AgentManager
from hyperforge.db.harness_storage import PostgresHarnessMemory, PostgresHarnessStorage
from hyperforge.harness_sdk import (
    HarnessConversation,
    HarnessEvent,
    HarnessMemory,
    HarnessMemoryProtocol,
    HarnessStorageProtocol,
)
from hyperforge.workflows import validate_workflow_code

router = APIRouter()


class ValidateWorkflowCodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str


class ValidateWorkflowCodeResponse(BaseModel):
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


class RuntimeSessionSnapshot(BaseModel):
    session_id: str
    agent_id: str
    workflow_id: str
    user_info: dict[str, str] = Field(default_factory=dict)
    rules: list[Any] = Field(default_factory=list)
    qa_history: list[dict[str, str]] = Field(default_factory=list)
    interactions: list[RuntimeInteractionSnapshot] = Field(default_factory=list)


def _resolve_harness_storage(
    request: Request, account: str, agent_id: str
) -> HarnessStorageProtocol | None:
    agent_manager = getattr(request.app, "agent_manager", None)
    if isinstance(agent_manager, AgentManager):
        return PostgresHarnessStorage(
            agent_manager.database,
            account=account,
            agent_id=agent_id,
        )
    getter = getattr(agent_manager, "get_harness_storage", None)
    if callable(getter):
        return getter(account, agent_id)
    return None


def _resolve_harness_memory(
    request: Request, account: str, agent_id: str
) -> HarnessMemoryProtocol | None:
    agent_manager = getattr(request.app, "agent_manager", None)
    if isinstance(agent_manager, AgentManager):
        return PostgresHarnessMemory(
            agent_manager.database,
            account=account,
            agent_id=agent_id,
        )
    getter = getattr(agent_manager, "get_harness_memory", None)
    if callable(getter):
        return getter(account, agent_id)
    return None


async def _ensure_agent(request: Request, account: str, agent_id: str) -> None:
    agent_manager = getattr(request.app, "agent_manager", None)
    if agent_manager is None:
        return
    try:
        await agent_manager.get_agent_config_basic(account, agent_id)
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/api/v2/workflows/validate-code",
    status_code=200,
    description="Validate Code Mode Python workflow_code with RestrictedPython and AST analysis",
    tags=["Workflows"],
)
@requires_one([StashRoles.OWNER, StashRoles.CONTRIBUTOR, StashRoles.MEMBER])
async def post_validate_workflow_code(
    request: Request,
    item: ValidateWorkflowCodeRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ValidateWorkflowCodeResponse:
    del request, x_stf_user, x_stf_account, x_stf_account_type
    try:
        validate_workflow_code(item.code)
    except ValueError as exc:
        return ValidateWorkflowCodeResponse(valid=False, error=str(exc))

    tree = ast.parse(item.code, filename="<workflow_code>", mode="exec")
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
    return ValidateWorkflowCodeResponse(
        valid=True,
        calls=calls,
        uses_parallel="parallel" in calls,
        uses_output="output" in calls,
        uses_emit_step="emit_step" in calls,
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
    storage = _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        return []
    return await storage.list_conversations(limit=limit)


@router.get(
    "/api/v2/agent/{agent_id}/harness/conversations/{conversation_id}/events",
    status_code=200,
    description="List ordered Harness events for a conversation",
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
) -> list[HarnessEvent]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    storage = _resolve_harness_storage(request, x_stf_account, agent_id)
    if storage is None:
        return []
    return [ev async for ev in storage.iter_events(conversation_id)]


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
    memory = _resolve_harness_memory(request, x_stf_account, agent_id)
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
    memory = _resolve_harness_memory(request, x_stf_account, agent_id)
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
    memory = _resolve_harness_memory(request, x_stf_account, agent_id)
    if memory is None:
        raise HTTPException(status_code=501, detail="Harness memory not available")
    await memory.forget(memory_id, scope=scope)
    return {"status": "deleted", "id": memory_id}


@router.get(
    "/api/v2/agent/{agent_id}/runtime/sessions",
    status_code=200,
    description="Inspect active in-process QuestionMemory sessions, Q&A history, contexts, and traces",
    tags=["Harness Memory & Trace"],
)
@requires_one([StashRoles.OWNER])
async def list_runtime_sessions(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[RuntimeSessionSnapshot]:
    del x_stf_user, x_stf_account_type
    await _ensure_agent(request, x_stf_account, agent_id)
    session_manager = getattr(request.app, "session_manager", None)
    if session_manager is None:
        return []

    snapshots: list[RuntimeSessionSnapshot] = []
    for session_id, session_mem in list(session_manager.memory.items()):
        if getattr(session_mem, "agent_id", None) != agent_id:
            continue
        mem_account = getattr(session_mem, "account_id", "")
        if mem_account and mem_account != x_stf_account:
            continue
        try:
            qas = await session_mem.qa_history()
            qa_list = [qa.model_dump(mode="json") for qa in qas]
        except Exception:
            qa_list = []

        raw_interactions = getattr(session_mem, "interactions", []) or []
        interactions = [
            RuntimeInteractionSnapshot(
                question_uuid=q.original_question_uuid,
                question=q.original_question,
                final_answer=q.final_answer,
                is_answered=q.is_answered,
                started_at=q.started_at.isoformat(),
                usage=q.usage,
                steps=[s.model_dump(mode="json") for s in q.steps],
                contexts=[c.model_dump(mode="json") for c in q.contexts],
                citations=(
                    q.final_answer_citations.model_dump(mode="json")
                    if q.final_answer_citations is not None
                    else None
                ),
                answer_urls=list(q.final_answer_urls),
                future_questions=list(q.future_questions.values()),
            )
            for q in raw_interactions
        ]
        snapshots.append(
            RuntimeSessionSnapshot(
                session_id=str(session_id),
                agent_id=session_mem.agent_id,
                workflow_id=session_mem.workflow_id,
                user_info=dict(session_mem.user_info),
                rules=[
                    r.model_dump(mode="json") if hasattr(r, "model_dump") else r
                    for r in session_mem.rules
                ],
                qa_history=qa_list,
                interactions=interactions,
            )
        )
    return snapshots
