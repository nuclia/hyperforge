from typing import TYPE_CHECKING, Annotated, Any, List
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from pydantic import BeforeValidator
from starlette.requests import Request

from hyperforge.agent_configurations import (
    AgentConfiguration,
    AgentConfigurationCreate,
    AgentConfigurationUpdate,
    AgentHarnessUpdate,
    default_configuration_parameters,
)
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import SkillID, StashRoles, ToolkitID
from hyperforge.configure import validate_toolkit
from hyperforge.db import exceptions
from hyperforge.db.agents import AgentManager
from hyperforge.harness_sdk import AgentSkill, ToolkitConfig
from hyperforge.models import Rules

if TYPE_CHECKING:
    from hyperforge.api.app import HTTPApplication

router = APIRouter()


async def _not_found_as_404(awaitable):
    try:
        return await awaitable
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post(
    "/api/v2/agent/{agent_id}/configurations",
    status_code=200,
    description=(
        "Create an agent configuration (`loop` mode with toolkits or `code` mode "
        "with `code`). If parameters are omitted, null, or empty, the MCP tool "
        "gets an optional string parameter `query` (User question)."
    ),
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def add_configuration(
    request: Request,
    agent_id: str,
    item: AgentConfigurationCreate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    if not item.parameters:
        item.parameters = default_configuration_parameters()

    await agent_manager.add_configuration(
        agent_id=agent_id, item=item, account=x_stf_account
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations",
    status_code=200,
    description="List Harness Agent Configurations",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER, StashRoles.CONTRIBUTOR, StashRoles.MEMBER])
async def list_configurations(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> List[AgentConfiguration]:
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    return await agent_manager.list_configurations(
        agent_id=agent_id, account=x_stf_account
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}",
    status_code=200,
    description="Get Agent Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER, StashRoles.CONTRIBUTOR, StashRoles.MEMBER])
async def get_configuration(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> AgentConfiguration:
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    return await _not_found_as_404(
        agent_manager.get_configuration(
            account=x_stf_account,
            agent_id=agent_id,
            config_id=config_id,
        )
    )


@router.patch(
    "/api/v2/agent/{agent_id}/configurations/{config_id}",
    status_code=200,
    description="Update Agent Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def update_configuration(
    request: Request,
    agent_id: str,
    config_id: str,
    item: AgentConfigurationUpdate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    await _not_found_as_404(
        agent_manager.update_configuration(
            config_id=config_id,
            agent_id=agent_id,
            item=item,
            account=x_stf_account,
        )
    )


@router.delete(
    "/api/v2/agent/{agent_id}/configurations/{config_id}",
    status_code=200,
    description="Delete Agent Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def delete_configuration(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    try:
        await agent_manager.delete_configuration(
            config_id=config_id,
            agent_id=agent_id,
            account=x_stf_account,
            deleted_by=x_stf_user,
        )
    except exceptions.ProtectedConfigurationError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except exceptions.NotFoundError:
        raise HTTPException(status_code=404, detail="Agent configuration not found")


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/rules",
    status_code=200,
    description="Set Configuration Rules Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def set_rules(
    request: Request,
    agent_id: str,
    config_id: str,
    item: Rules,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    await _not_found_as_404(
        agent_manager.set_configuration_rules(
            agent_id=agent_id,
            config_id=config_id,
            account=x_stf_account,
            rules=item,
        )
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/rules",
    status_code=200,
    description="Get Configuration Rules Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def get_rules(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    return await _not_found_as_404(
        agent_manager.get_configuration_rules(
            agent_id=agent_id, config_id=config_id, account=x_stf_account
        )
    )


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/harness",
    status_code=200,
    description="Get Configuration Harness Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_harness(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> AgentHarnessUpdate:
    agent_manager: AgentManager = request.app.agent_manager
    return await _not_found_as_404(
        agent_manager.get_configuration_harness(
            account=x_stf_account,
            agent_id=agent_id,
            config_id=config_id,
        )
    )


@router.patch(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/harness",
    status_code=200,
    description="Update Configuration Harness Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def patch_configuration_harness(
    request: Request,
    agent_id: str,
    config_id: str,
    item: AgentHarnessUpdate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> None:
    agent_manager: AgentManager = request.app.agent_manager
    await _not_found_as_404(
        agent_manager.set_configuration_harness(
            account=x_stf_account,
            agent_id=agent_id,
            config_id=config_id,
            item=item,
        )
    )


@router.post(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/toolkits",
    status_code=200,
    description="Attach Toolkit to Configuration",
    tags=["Configuration Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def add_configuration_toolkit(
    request: Request,
    agent_id: str,
    config_id: str,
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
            config_id=config_id,
            toolkit=item,
        )
    )
    return ToolkitID(id=tk_id)


@router.get(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/toolkits",
    status_code=200,
    description="List Configuration Toolkits",
    tags=["Configuration Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def get_configuration_toolkits(
    request: Request,
    agent_id: str,
    config_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> List[Any]:
    agent_manager: AgentManager = request.app.agent_manager
    return await _not_found_as_404(
        agent_manager.get_toolkits(
            account=x_stf_account,
            agent_id=agent_id,
            config_id=config_id,
        )
    )


@router.patch(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/toolkits/{toolkit_id}",
    status_code=200,
    description="Update Configuration Toolkit",
    tags=["Configuration Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def patch_configuration_toolkit(
    request: Request,
    agent_id: str,
    config_id: str,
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
            config_id=config_id,
            toolkit_id=toolkit_id,
            toolkit=item,
        )
    )


@router.delete(
    "/api/v2/agent/{agent_id}/configurations/{config_id}/toolkits/{toolkit_id}",
    status_code=200,
    description="Delete Configuration Toolkit",
    tags=["Configuration Toolkits"],
)
@requires_one([StashRoles.OWNER])
async def delete_configuration_toolkit(
    request: Request,
    agent_id: str,
    config_id: str,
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
            config_id=config_id,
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
