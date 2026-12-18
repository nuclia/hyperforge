from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query
from nucliadb_models import ResourceCreated
from nucliadb_models.resource import Resource, ResourceList
from nucliadb_sdk import NucliaDBAsync
from nucliadb_sdk.v2.exceptions import NotFoundError

from hyperforge import logger
from hyperforge.api.authentication import requires_one
from hyperforge.api.models import (
    DEFAULT_RESOURCE_LIST_PAGE_SIZE,
    SessionData,
    StashRoles,
)
from hyperforge.api.request import Request
from hyperforge.api.session import (
    create_session_resource,
    delete_session_resource,
    get_session_resource,
    list_session_resources,
    update_session_resource,
)
from hyperforge.api.utils import requires_nucliadb_memory

router = APIRouter()


def _require_ndb_writer(request: Request) -> NucliaDBAsync:
    ndb = request.app.arag_writer
    if ndb is None:
        raise HTTPException(
            status_code=501, detail="NucliaDB session storage not configured"
        )
    return ndb


def _require_ndb_reader(request: Request) -> NucliaDBAsync:
    ndb = request.app.arag_reader
    if ndb is None:
        raise HTTPException(
            status_code=501, detail="NucliaDB session storage not configured"
        )
    return ndb


@router.post(
    "/api/v2/agent/{agent_id}/sessions",
    status_code=200,
    description="Create session",
    tags=["Sessions"],
)
@requires_one([StashRoles.OWNER])
@requires_nucliadb_memory
async def create_session(
    request: Request,
    item: SessionData,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> ResourceCreated:
    ndb = _require_ndb_writer(request)

    try:
        created = await create_session_resource(
            ndb=ndb,
            agent_id=agent_id,
            slug=item.slug,
            title=item.name,
            summary=item.summary,
            data=item.data,
            format=item.format,
        )
        return created
    except Exception as e:
        logger.exception(f"Error creating session on nucliadb: {e}")
        raise HTTPException(status_code=422, detail="Failed to create session")


@router.patch(
    "/api/v2/agent/{agent_id}/session/{session}",
    status_code=200,
    description="Update session",
    tags=["Sessions"],
)
@requires_one([StashRoles.OWNER])
@requires_nucliadb_memory
async def patch_session(
    request: Request,
    agent_id: str,
    session: str,
    item: SessionData,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    ndb = _require_ndb_writer(request)
    try:
        await update_session_resource(
            ndb=ndb,
            agent_id=agent_id,
            session_id=session,
            title=item.name,
            summary=item.summary,
            data=item.data,
            format=item.format,
        )
    except NotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")


@router.delete(
    "/api/v2/agent/{agent_id}/session/{session}",
    status_code=200,
    description="Delete session",
    tags=["Sessions"],
)
@requires_one([StashRoles.OWNER])
@requires_nucliadb_memory
async def delete_session(
    request: Request,
    agent_id: str,
    session: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    ndb = _require_ndb_writer(request)
    try:
        await delete_session_resource(
            ndb=ndb,
            agent_id=agent_id,
            session_id=session,
        )
    except NotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get(
    "/api/v2/agent/{agent_id}/sessions",
    status_code=200,
    description="List sessions",
    tags=["Sessions"],
)
@requires_one([StashRoles.OWNER])
@requires_nucliadb_memory
async def get_sessions(
    request: Request,
    agent_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
    page: Annotated[int, Query(description="Requested page number (0-based)")] = 0,
    size: Annotated[
        int, Query(description="Page size")
    ] = DEFAULT_RESOURCE_LIST_PAGE_SIZE,
) -> ResourceList:
    ndb = _require_ndb_reader(request)

    return await list_session_resources(
        ndb=ndb,
        agent_id=agent_id,
        page=page,
        size=size,
    )


@router.get(
    "/api/v2/agent/{agent_id}/session/{session}",
    status_code=200,
    description="Get session",
    tags=["Sessions"],
)
@requires_one([StashRoles.OWNER])
@requires_nucliadb_memory
async def get_session(
    request: Request,
    agent_id: str,
    session: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> Resource:
    ndb = _require_ndb_reader(request)
    try:
        return await get_session_resource(
            ndb=ndb,
            agent_id=agent_id,
            session_id=session,
            show=["basic", "values"],
        )
    except NotFoundError:
        raise HTTPException(status_code=404, detail="Session not found")
