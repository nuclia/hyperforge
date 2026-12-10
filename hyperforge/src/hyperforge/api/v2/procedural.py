"""REST API v2 endpoints for versioned Procedural Graphs, Decision Audit, and RL tuning."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from hyperforge.api.authentication import requires_one
from hyperforge.api.models import StashRoles
from hyperforge.db import exceptions
from hyperforge.db.agents import AgentManager
from hyperforge.harness_sdk import (
    AuditTrajectory,
    EdgeEmpiricalMetrics,
    compute_edge_empirical_metrics,
    export_rl_transitions_jsonl,
)
from hyperforge.procedural import (
    EvolutionSettings,
    GraphEdits,
    GraphVersionDiff,
    GraphVersionStatus,
    GuidanceRuntimeSettings,
    NodeGuidancePolicy,
    ProceduralEvolutionRun,
    ProceduralGraph,
    ProceduralGraphBinding,
    ProceduralGraphVersion,
    SelectiveGuidanceBandit,
    diff_procedural_graphs,
)

router = APIRouter()


class PutProceduralGraphRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: ProceduralGraph | None = None
    skeleton: bool = False
    guidance_settings: GuidanceRuntimeSettings | None = None
    evolution_settings: EvolutionSettings | None = None
    parent_version_id: str | None = None
    comment: str | None = None
    promote: bool = True


class PatchProceduralSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guidance_settings: GuidanceRuntimeSettings | None = None
    evolution_settings: EvolutionSettings | None = None


class ApplyGraphEditsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edits: GraphEdits
    parent_version_id: str | None = None
    available_tools: list[str] | None = None
    comment: str | None = None
    promote: bool = False


class RollbackGraphRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str | None = None


class AttachRewardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reward: float
    source: str = "external"
    breakdown: dict[str, Any] = Field(default_factory=dict)
    step_rewards: dict[int, float] | None = None


async def _ensure_configuration(
    agent_manager: AgentManager, account: str, agent_id: str, config_id: str
) -> None:
    try:
        await agent_manager.ensure_configuration_active(account, agent_id, config_id)
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph",
    status_code=200,
    description="Get Configuration Procedural Graph Binding and Active Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_procedural_graph(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphBinding | None:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.procedural_store.get_binding(
        x_stf_account, agent_id, config_id
    )


@router.put(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph",
    status_code=200,
    description="Create and Optionally Activate a Procedural Graph Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def put_configuration_procedural_graph(
    request: Request,
    agent_id: str,
    config_id: str,
    item: PutProceduralGraphRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphVersion:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    if item.graph is None and not item.skeleton:
        raise HTTPException(
            status_code=400,
            detail="Either `graph` must be provided or `skeleton` must be true",
        )
    graph = item.graph if item.graph is not None else ProceduralGraph.skeleton()
    if item.guidance_settings is not None or item.evolution_settings is not None:
        await agent_manager.procedural_store.upsert_settings(
            x_stf_account,
            agent_id,
            config_id,
            guidance_settings=item.guidance_settings,
            evolution_settings=item.evolution_settings,
        )
    binding = await agent_manager.procedural_store.get_binding(
        x_stf_account, agent_id, config_id
    )
    parent_id = item.parent_version_id or (
        binding.active_version_id if binding else None
    )
    return await agent_manager.procedural_store.create_version(
        x_stf_account,
        agent_id,
        config_id,
        graph,
        parent_version_id=parent_id,
        status="active" if item.promote else "draft",
        source="skeleton" if item.graph is None else "manual",
        created_by=x_stf_user,
        comment=item.comment,
        promote=item.promote,
    )


@router.patch(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/settings",
    status_code=200,
    description="Update Procedural Guidance & Evolution Settings",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def patch_configuration_procedural_settings(
    request: Request,
    agent_id: str,
    config_id: str,
    item: PatchProceduralSettingsRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphBinding:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.procedural_store.upsert_settings(
        x_stf_account,
        agent_id,
        config_id,
        guidance_settings=item.guidance_settings,
        evolution_settings=item.evolution_settings,
    )


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/edits",
    status_code=200,
    description="Apply Validated GraphEdits to Create a Candidate Procedural Graph Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def apply_configuration_procedural_edits(
    request: Request,
    agent_id: str,
    config_id: str,
    item: ApplyGraphEditsRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphVersion:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    parent_id = item.parent_version_id
    if parent_id is None:
        binding = await agent_manager.procedural_store.get_binding(
            x_stf_account, agent_id, config_id
        )
        parent_id = binding.active_version_id if binding else None
    if parent_id is None:
        raise HTTPException(
            status_code=400,
            detail="No parent_version_id provided and the configuration has no active graph version",
        )
    try:
        return await agent_manager.procedural_store.apply_edits(
            x_stf_account,
            agent_id,
            config_id,
            parent_version_id=parent_id,
            edits=item.edits,
            available_tools=item.available_tools,
            source="manual",
            created_by=x_stf_user,
            comment=item.comment,
            promote=item.promote,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/versions",
    status_code=200,
    description="List Historical Procedural Graph Versions",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def list_configuration_procedural_versions(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    status: Annotated[GraphVersionStatus | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[ProceduralGraphVersion]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.procedural_store.list_versions(
        x_stf_account,
        agent_id,
        config_id,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/versions/{version_id}",
    status_code=200,
    description="Get Specific Procedural Graph Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_procedural_version(
    request: Request,
    agent_id: str,
    config_id: str,
    version_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphVersion:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    ver = await agent_manager.procedural_store.get_version(version_id)
    if (
        ver is None
        or ver.account != x_stf_account
        or ver.agent_id != agent_id
        or ver.config_id != config_id
    ):
        raise HTTPException(
            status_code=404, detail="Procedural graph version not found"
        )
    return ver


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/versions/{version_id}/diff",
    status_code=200,
    description="Diff a Procedural Graph Version Against Its Parent or Another Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def diff_configuration_procedural_version(
    request: Request,
    agent_id: str,
    config_id: str,
    version_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    from_version_id: Annotated[str | None, Query()] = None,
) -> GraphVersionDiff:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    target = await agent_manager.procedural_store.get_version(version_id)
    if (
        target is None
        or target.account != x_stf_account
        or target.agent_id != agent_id
        or target.config_id != config_id
    ):
        raise HTTPException(status_code=404, detail="Target version not found")
    source_id = from_version_id or target.parent_version_id
    if source_id is None:
        raise HTTPException(
            status_code=400,
            detail="Version has no parent_version_id; specify from_version_id explicitly",
        )
    base = await agent_manager.procedural_store.get_version(source_id)
    if (
        base is None
        or base.account != x_stf_account
        or base.agent_id != agent_id
        or base.config_id != config_id
    ):
        raise HTTPException(status_code=404, detail="Base version not found")
    return diff_procedural_graphs(base, target)


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/versions/{version_id}/promote",
    status_code=200,
    description="Promote a Procedural Graph Version to Active",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def promote_configuration_procedural_version(
    request: Request,
    agent_id: str,
    config_id: str,
    version_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ProceduralGraphVersion:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    try:
        return await agent_manager.procedural_store.promote_version(
            x_stf_account, agent_id, config_id, version_id
        )
    except ValueError as exc:
        code = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/versions/{version_id}/rollback",
    status_code=200,
    description="Rollback Configuration Procedural Graph to a Previous Historical Version",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def rollback_configuration_procedural_version(
    request: Request,
    agent_id: str,
    config_id: str,
    version_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    item: RollbackGraphRequest | None = None,
) -> ProceduralGraphVersion:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    try:
        return await agent_manager.procedural_store.rollback_to_version(
            x_stf_account,
            agent_id,
            config_id,
            version_id,
            created_by=x_stf_user,
            comment=item.comment if item else None,
        )
    except ValueError as exc:
        code = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/rejection-memory",
    status_code=200,
    description="Get Bounded Rejection Memory for Self-Evolution Refiner",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_rejection_memory(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    limit: Annotated[int, Query(ge=0, le=100)] = 10,
    max_chars: Annotated[int, Query(ge=1, le=200000)] = 16000,
) -> list[dict[str, Any]]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.procedural_store.get_rejection_memory(
        x_stf_account, agent_id, config_id, limit=limit, max_chars=max_chars
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/procedural-graph/evolution-runs",
    status_code=200,
    description="List Procedural Graph Self-Evolution Runs",
    tags=["Procedural Graphs"],
)
@requires_one([StashRoles.OWNER])
async def list_configuration_evolution_runs(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[ProceduralEvolutionRun]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.procedural_store.list_evolution_runs(
        x_stf_account, agent_id, config_id, limit=limit
    )


# ---------------------------------------------------------------------------
# Harness Decision Audit & RL Analytics Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/episodes",
    status_code=200,
    description="Query Audited Harness Decision Episodes",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def list_configuration_audit_episodes(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    graph_fingerprint: Annotated[str | None, Query()] = None,
    outcome_status: Annotated[str | None, Query()] = None,
    min_reward: Annotated[float | None, Query()] = None,
    max_reward: Annotated[float | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AuditTrajectory]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    return await agent_manager.audit_store.query_episodes(
        account=x_stf_account,
        agent_id=agent_id,
        config_id=config_id,
        graph_fingerprint=graph_fingerprint,
        outcome_status=outcome_status,
        min_reward=min_reward,
        max_reward=max_reward,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/episodes/{episode_id}",
    status_code=200,
    description="Get Full Audited Episode Trajectory",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_audit_episode(
    request: Request,
    agent_id: str,
    config_id: str,
    episode_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> AuditTrajectory:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    traj = await agent_manager.audit_store.get_episode(episode_id)
    if (
        traj is None
        or traj.episode.account != x_stf_account
        or traj.episode.agent_id != agent_id
        or traj.episode.config_id != config_id
    ):
        raise HTTPException(status_code=404, detail="Audit episode not found")
    return traj


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/episodes/{episode_id}/reward",
    status_code=200,
    description="Attach Scalar and Step-Level RL Rewards to an Audited Episode",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def attach_configuration_episode_reward(
    request: Request,
    agent_id: str,
    config_id: str,
    episode_id: str,
    item: AttachRewardRequest,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> AuditTrajectory:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    traj = await agent_manager.audit_store.get_episode(episode_id)
    if (
        traj is None
        or traj.episode.account != x_stf_account
        or traj.episode.agent_id != agent_id
        or traj.episode.config_id != config_id
    ):
        raise HTTPException(status_code=404, detail="Audit episode not found")
    await agent_manager.audit_store.attach_reward(
        episode_id,
        reward=item.reward,
        source=item.source,
        breakdown=item.breakdown,
        step_rewards=item.step_rewards,
    )
    updated = await agent_manager.audit_store.get_episode(episode_id)
    assert updated is not None
    return updated


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/export",
    status_code=200,
    description="Export Audited Trajectories as JSONL RL Transition Tuples",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def export_configuration_rl_dataset(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    gamma: Annotated[float, Query(ge=0.0, le=1.0)] = 0.99,
    graph_fingerprint: Annotated[str | None, Query()] = None,
    min_reward: Annotated[float | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> PlainTextResponse:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    trajectories = await agent_manager.audit_store.query_episodes(
        account=x_stf_account,
        agent_id=agent_id,
        config_id=config_id,
        graph_fingerprint=graph_fingerprint,
        min_reward=min_reward,
        limit=limit,
    )
    jsonl_body = export_rl_transitions_jsonl(trajectories, gamma=gamma)
    return PlainTextResponse(jsonl_body, media_type="application/x-ndjson")


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/edge-metrics",
    status_code=200,
    description="Compute Per-Edge Empirical Reward, Failure, and Token Metrics",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_edge_metrics(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    graph_fingerprint: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> list[EdgeEmpiricalMetrics]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    trajectories = await agent_manager.audit_store.query_episodes(
        account=x_stf_account,
        agent_id=agent_id,
        config_id=config_id,
        graph_fingerprint=graph_fingerprint,
        limit=limit,
    )
    return compute_edge_empirical_metrics(trajectories)


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/audit/guidance-policy",
    status_code=200,
    description="Estimate Selective Guidance Bandit Policy per Graph Node",
    tags=["Harness Audit & RL"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_guidance_policy(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    token_cost_weight: Annotated[float, Query(ge=0.0)] = 0.00002,
    min_samples_per_arm: Annotated[int, Query(ge=1)] = 2,
    gamma: Annotated[float, Query(ge=0.0, le=1.0)] = 0.99,
    graph_fingerprint: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
) -> list[NodeGuidancePolicy]:
    agent_manager: AgentManager = request.app.agent_manager
    await _ensure_configuration(agent_manager, x_stf_account, agent_id, config_id)
    trajectories = await agent_manager.audit_store.query_episodes(
        account=x_stf_account,
        agent_id=agent_id,
        config_id=config_id,
        graph_fingerprint=graph_fingerprint,
        limit=limit,
    )
    bandit = SelectiveGuidanceBandit(
        token_cost_weight=token_cost_weight,
        min_samples_per_arm=min_samples_per_arm,
    )
    bandit.fit_trajectories(trajectories, gamma=gamma)
    return bandit.summary()
