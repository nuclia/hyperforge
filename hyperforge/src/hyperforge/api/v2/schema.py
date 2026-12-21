from typing import Annotated

from fastapi import APIRouter, Header

from hyperforge.api.authentication import requires_one
from hyperforge.api.models import StashRoles
from hyperforge.api.request import Request
from hyperforge.configure import (
    get_driver_agent_schemas,
    get_registered_skills,
    get_toolkit_schemas,
)

router = APIRouter()


@router.get(
    "/api/v2/agent/{agent_id}/schema",
    status_code=200,
    description="Get Harness Agent Schema (drivers, toolkits, skills)",
    tags=["Harness Agent"],
    include_in_schema=False,
)
@requires_one([StashRoles.OWNER])
async def get_schema(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    return {
        "drivers": get_driver_agent_schemas(
            running_environment=request.app.settings.running_environment,
            account_id=x_stf_account,
        ),
        "toolkits": get_toolkit_schemas(
            running_environment=request.app.settings.running_environment,
            account_id=x_stf_account,
        ),
        "skills": [skill.model_dump(mode="json") for skill in get_registered_skills()],
    }
