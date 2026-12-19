from typing import Annotated

from fastapi import APIRouter, Header, HTTPException
from starlette.requests import Request

from hyperforge import exceptions
from hyperforge.agent_manager import AgentManagerProtocol as AgentManager
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import PromptID, StashRoles
from hyperforge.prompts import PromptConfig

router = APIRouter()


@router.post(
    "/api/v2/agent/{agent_id}/prompts",
    status_code=200,
    description="Add Prompt to Agent",
    tags=["Prompt Management"],
)
@requires_one([StashRoles.OWNER])
async def add_prompt(
    request: Request,
    agent_id: str,
    item: PromptConfig,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> PromptID:
    agent_manager: AgentManager = request.app.agent_manager
    prompt_id = await agent_manager.add_prompt(
        account=x_stf_account,
        agent_id=agent_id,
        prompt=item,
    )
    return PromptID(id=prompt_id)


@router.patch(
    "/api/v2/agent/{agent_id}/prompt/{prompt_id}",
    status_code=200,
    description="Update Prompt of Agent",
    tags=["Prompt Management"],
)
@requires_one([StashRoles.OWNER])
async def patch_prompt(
    request: Request,
    agent_id: str,
    prompt_id: str,
    item: PromptConfig,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    agent_manager: AgentManager = request.app.agent_manager

    await agent_manager.set_prompt(
        account=x_stf_account, agent_id=agent_id, prompt=item, prompt_id=prompt_id
    )


@router.delete(
    "/api/v2/agent/{agent_id}/prompt/{prompt_id}",
    status_code=200,
    description="Delete prompt id",
    tags=["Prompt Management"],
)
@requires_one([StashRoles.OWNER])
async def delete_prompt(
    request: Request,
    agent_id: str,
    prompt_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    agent_manager: AgentManager = request.app.agent_manager

    return await agent_manager.delete_prompt(
        account=x_stf_account, agent_id=agent_id, prompt_id=prompt_id
    )


@router.get(
    "/api/v2/agent/{agent_id}/prompts",
    status_code=200,
    description="List Agent Prompts",
    tags=["Prompt Management"],
)
@requires_one([StashRoles.OWNER])
async def get_prompts(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[PromptConfig]:
    agent_manager: AgentManager = request.app.agent_manager

    prompts = await agent_manager.get_prompts(
        account=x_stf_account,
        agent_id=agent_id,
    )
    return prompts


@router.get(
    "/api/v2/agent/{agent_id}/prompt/{prompt_id}",
    status_code=200,
    description="Get Agent Prompt",
    tags=["Prompt Management"],
)
@requires_one([StashRoles.OWNER])
async def get_prompt(
    request: Request,
    agent_id: str,
    prompt_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> PromptConfig:
    agent_manager: AgentManager = request.app.agent_manager

    try:
        return await agent_manager.get_prompt(
            account=x_stf_account, agent_id=agent_id, prompt_id=prompt_id
        )
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
