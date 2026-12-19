from typing import TYPE_CHECKING, Annotated, Any, List
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from pydantic import BeforeValidator
from starlette.requests import Request

from hyperforge import exceptions
from hyperforge.agent_manager import AgentManagerProtocol as AgentManager
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import SkillID, StashRoles, ToolkitID
from hyperforge.configure import validate_toolkit
from hyperforge.harness.config import AgentConfiguration
from hyperforge.harness_sdk import AgentSkill, ToolkitConfig

if TYPE_CHECKING:
    pass

router = APIRouter()


async def _not_found_as_404(awaitable):
    try:
        return await awaitable
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/v2/agent/{agent_id}/config", tags=["Agents"])
@requires_one([StashRoles.OWNER])
async def get_configuration(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> AgentConfiguration:
    manager: AgentManager = request.app.agent_manager
    return await _not_found_as_404(manager.get_configuration(x_stf_account, agent_id))


@router.put("/api/v2/agent/{agent_id}/config", tags=["Agents"])
@requires_one([StashRoles.OWNER])
async def put_configuration(
    request: Request,
    agent_id: str,
    item: AgentConfiguration,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    manager: AgentManager = request.app.agent_manager
    await _not_found_as_404(manager.set_configuration(x_stf_account, agent_id, item))
    if hasattr(request.app, "mcp_server_pool"):
        await request.app.mcp_server_pool.remove_agents({agent_id})


@router.post(
    "/api/v2/agent/{agent_id}/toolkits",
    status_code=200,
    description="Attach Toolkit to Agent",
    tags=["Agent Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def add_configuration_toolkit(
    request: Request,
    agent_id: str,
    item: Annotated[ToolkitConfig, BeforeValidator(validate_toolkit)],
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ToolkitID:
    agent_manager: AgentManager = request.app.agent_manager
    tk_id = await _not_found_as_404(
        agent_manager.add_toolkit(
            account=x_stf_account,
            agent_id=agent_id,
            toolkit=item,
        )
    )
    return ToolkitID(id=tk_id)


@router.get(
    "/api/v2/agent/{agent_id}/toolkits",
    status_code=200,
    description="List Agent Toolkits",
    tags=["Agent Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_toolkits(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> List[Any]:
    agent_manager: AgentManager = request.app.agent_manager
    return await _not_found_as_404(
        agent_manager.get_toolkits(
            account=x_stf_account,
            agent_id=agent_id,
        )
    )


@router.patch(
    "/api/v2/agent/{agent_id}/toolkits/{toolkit_id}",
    status_code=200,
    description="Update Agent Toolkit",
    tags=["Agent Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def patch_configuration_toolkit(
    request: Request,
    agent_id: str,
    toolkit_id: UUID,
    item: Annotated[ToolkitConfig, BeforeValidator(validate_toolkit)],
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    agent_manager: AgentManager = request.app.agent_manager
    await _not_found_as_404(
        agent_manager.patch_toolkit(
            account=x_stf_account,
            agent_id=agent_id,
            toolkit_id=toolkit_id,
            toolkit=item,
        )
    )


@router.delete(
    "/api/v2/agent/{agent_id}/toolkits/{toolkit_id}",
    status_code=200,
    description="Delete Agent Toolkit",
    tags=["Agent Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def delete_configuration_toolkit(
    request: Request,
    agent_id: str,
    toolkit_id: UUID,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    agent_manager: AgentManager = request.app.agent_manager
    await _not_found_as_404(
        agent_manager.delete_toolkit(
            account=x_stf_account,
            agent_id=agent_id,
            toolkit_id=toolkit_id,
        )
    )


@router.post(
    "/api/v2/agent/{agent_id}/skills",
    status_code=200,
    description="Add Skill to Agent",
    tags=["Agent Skills"],
)
@requires_one([StashRoles.OWNER])
async def add_agent_skill(
    request: Request,
    agent_id: str,
    item: AgentSkill,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> SkillID:
    agent_manager: AgentManager = request.app.agent_manager
    row_id = await agent_manager.add_skill(
        account=x_stf_account, agent_id=agent_id, skill=item
    )
    return SkillID(id=row_id)


@router.get(
    "/api/v2/agent/{agent_id}/skills",
    status_code=200,
    description="List Agent Skills",
    tags=["Agent Skills"],
)
@requires_one([StashRoles.OWNER])
async def get_agent_skills(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> List[AgentSkill]:
    agent_manager: AgentManager = request.app.agent_manager
    return await agent_manager.get_skills(account=x_stf_account, agent_id=agent_id)


@router.patch(
    "/api/v2/agent/{agent_id}/skills/{skill_id}",
    status_code=200,
    description="Update Agent Skill",
    tags=["Agent Skills"],
)
@requires_one([StashRoles.OWNER])
async def patch_agent_skill(
    request: Request,
    agent_id: str,
    skill_id: str,
    item: AgentSkill,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    agent_manager: AgentManager = request.app.agent_manager
    await agent_manager.patch_skill(
        account=x_stf_account,
        agent_id=agent_id,
        skill_id=skill_id,
        skill=item,
    )


@router.delete(
    "/api/v2/agent/{agent_id}/skills/{skill_id}",
    status_code=200,
    description="Delete Agent Skill",
    tags=["Agent Skills"],
)
@requires_one([StashRoles.OWNER])
async def delete_agent_skill(
    request: Request,
    agent_id: str,
    skill_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    agent_manager: AgentManager = request.app.agent_manager
    await agent_manager.delete_skill(
        account=x_stf_account, agent_id=agent_id, skill_id=skill_id
    )
