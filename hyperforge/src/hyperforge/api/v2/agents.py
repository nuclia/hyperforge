from typing import TYPE_CHECKING, Annotated, Any, Dict

from fastapi import APIRouter, Header
from pydantic import BeforeValidator
from starlette.requests import Request

from hyperforge.agent_manager import AgentManagerProtocol as AgentManager
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import DriverID, StashRoles
from hyperforge.configure import validate_driver
from hyperforge.driver import DriverConfig
from hyperforge.encryption import dump_without_encrypted_fields
from hyperforge.models import Rules

if TYPE_CHECKING:
    from hyperforge.api.app import HTTPApplication

router = APIRouter()


@router.post(
    "/api/v2/agent/{agent_id}/rules",
    status_code=200,
    description="Set Agent Rules Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def set_rules(
    request: Request,
    agent_id: str,
    item: Rules,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    await agent_manager.set_rules(agent_id=agent_id, account=x_stf_account, rules=item)


@router.get(
    "/api/v2/agent/{agent_id}/rules",
    status_code=200,
    description="Get Agent Rules Configuration",
    tags=["Agent Configurations"],
)
@requires_one([StashRoles.OWNER])
async def get_rules(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    agent_manager: AgentManager = app.agent_manager

    return await agent_manager.get_rules(agent_id=agent_id, account=x_stf_account)


@router.post(
    "/api/v2/agent/{agent_id}/drivers",
    status_code=200,
    description="Add Driver Configuration",
    tags=["Drivers"],
)
@requires_one([StashRoles.OWNER])
async def add_driver(
    request: Request,
    agent_id: str,
    item: Annotated[DriverConfig, BeforeValidator(validate_driver)],
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> DriverID:
    agent_manager: AgentManager = request.app.agent_manager
    driver_id = await agent_manager.add_driver(
        account=x_stf_account,
        agent_id=agent_id,
        config=item,
    )
    return DriverID(id=driver_id)


@router.patch(
    "/api/v2/agent/{agent_id}/driver/{driver}",
    status_code=200,
    description="Update Driver Configuration",
    tags=["Drivers"],
)
@requires_one([StashRoles.OWNER])
async def patch_driver(
    request: Request,
    agent_id: str,
    driver: str,
    item: Annotated[DriverConfig, BeforeValidator(validate_driver)],
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    agent_manager: AgentManager = request.app.agent_manager

    await agent_manager.patch_driver(
        account=x_stf_account, agent_id=agent_id, config=item, driver=driver
    )


@router.delete(
    "/api/v2/agent/{agent_id}/driver/{driver}",
    status_code=200,
    description="Delete Driver Configuration",
    tags=["Drivers"],
)
@requires_one([StashRoles.OWNER])
async def delete_driver(
    request: Request,
    agent_id: str,
    driver: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    agent_manager: AgentManager = request.app.agent_manager

    return await agent_manager.delete_driver(
        account=x_stf_account, agent_id=agent_id, driver=driver
    )


@router.get(
    "/api/v2/agent/{agent_id}/drivers",
    status_code=200,
    description="List Agent Drivers",
    tags=["Drivers"],
)
@requires_one([StashRoles.OWNER])
async def get_drivers(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[Dict[str, Any]]:
    agent_manager: AgentManager = request.app.agent_manager

    drivers: list[DriverConfig] = await agent_manager.get_drivers(
        account=x_stf_account,
        agent_id=agent_id,
    )
    return [dump_without_encrypted_fields(driver) for driver in drivers]
