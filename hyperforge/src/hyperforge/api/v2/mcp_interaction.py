import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from typing import TYPE_CHECKING, Annotated, Any, Iterable, Sequence, TypeAlias

import anyio
from fastapi import APIRouter, Header, HTTPException
from mcp.server.fastmcp.exceptions import ResourceError
from mcp.server.lowlevel.helper_types import ReadResourceContents
from mcp.server.lowlevel.server import Server as MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import (
    EmbeddedResource,
    GetPromptResult,
    ImageContent,
    JSONRPCMessage,
    JSONRPCRequest,
    Prompt,
    PromptMessage,
    Resource,
    ResourceTemplate,
    TextContent,
    Tool,
)
from nucliadb_sdk import NucliaDBAsync
from pydantic import AnyUrl
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import Response

from hyperforge.agent_configurations import (
    AgentConfiguration,
    default_configuration_parameters,
)
from hyperforge.api import logger
from hyperforge.api.authentication import requires_one
from hyperforge.api.mcp_server_pool import (
    ManagedMCPServer,
    MCPRequestLease,
    MCPServerKey,
)
from hyperforge.api.mcp_transport import (
    MCPTransport,
    control_response,
    reserve_request,
)
from hyperforge.api.models import AgentRole, InteractionRequest
from hyperforge.api.settings import Settings as ApiSettings
from hyperforge.api.v2.interaction import WebsocketReceiver, stream_response
from hyperforge.api.v2.mcp_content import convert_arag_answer_to_content
from hyperforge.db.agents import AgentManager
from hyperforge.interaction import AnswerOperation, Provider
from hyperforge.prompts import PromptConfig
from hyperforge.pubsub import UserToAgentInteraction
from hyperforge.standalone.config import StandaloneAgentConfig
from hyperforge.standalone.oauth import force_https_metadata, get_enabled_mcp_auth
from hyperforge.standalone.settings import StandaloneSettings

if TYPE_CHECKING:
    from hyperforge.api.app import HTTPApplication
    from hyperforge.standalone.app import StandaloneApplication

    MCPApplication: TypeAlias = HTTPApplication | StandaloneApplication

router = APIRouter()

SUPPORTED_OAUTH_CREDENTIAL_PROVIDERS = frozenset(
    {Provider.SHAREFILE_OAUTH, Provider.GOOGLE_OAUTH, Provider.AZURE_OAUTH}
)


async def list_tools(configurations: list[AgentConfiguration]) -> list[Tool]:
    return [
        Tool(
            name=configuration.name,
            description=configuration.description,
            inputSchema={
                "type": "object",
                "required": configuration.required,
                "properties": (
                    configuration.parameters
                    if configuration.parameters is not None
                    else default_configuration_parameters()
                ),
            },
        )
        for configuration in configurations
    ]


def get_standalone_mcp_tool(app: "MCPApplication", agent_id: str) -> Tool | None:
    if not isinstance(app.mcp_settings, StandaloneSettings):
        return None

    agent = app._agents_cfg.get(agent_id)
    if not isinstance(agent, StandaloneAgentConfig) or agent.mcp is None:
        raise HTTPException(status_code=404, detail="MCP is not enabled for this agent")
    export = agent.mcp
    return Tool(
        name=export.tool_name,
        description=export.description
        if export.description is not None
        else agent.description,
        inputSchema=export.input_schema
        or {
            "type": "object",
            "properties": default_configuration_parameters(),
        },
    )


async def list_prompts(prompts: list[PromptConfig]) -> list[Prompt]:
    """List all available prompts."""
    return [Prompt(**prompt.model_dump()) for prompt in prompts]


async def call_tool(
    app: "MCPApplication",
    mcp_server: MCPServer,
    x_stf_account: str,
    agent_id: str,
    session: str,
    configurations: list[AgentConfiguration],
    name: str,
    arguments: dict[str, Any],
    *,
    exported_tool: Tool | None = None,
) -> Sequence[TextContent | ImageContent | EmbeddedResource]:
    """Call a tool by name with arguments."""
    if exported_tool is not None:
        if name != exported_tool.name:
            raise ResourceError(f"Unknown tool: {name}")
        config_id = "default"
        required = exported_tool.inputSchema.get("required", [])
        description = exported_tool.description
    else:
        configuration = next((w for w in configurations if w.name == name), None)
        if configuration is None:
            raise ResourceError(f"Unknown tool: {name}")
        config_id = configuration.id
        required = configuration.required
        description = configuration.description

    for parameter in required:
        if parameter not in arguments:
            raise ResourceError(f"Missing required parameter: {parameter}")

    question = f"Calling tool: {description or name} with arguments: {arguments}"
    current_request = mcp_server.request_context.request
    if not isinstance(current_request, Request):
        raise ResourceError("Current MCP HTTP request is unavailable")
    interaction_headers = _prepare_interaction_headers(
        app, agent_id, current_request.headers
    )
    user_id = interaction_headers.get("x-stf-user")
    if not user_id:
        raise ResourceError("Authenticated user identity is required")

    interaction = InteractionRequest(
        question=question, headers=interaction_headers, arguments=arguments
    )
    mcp_session = mcp_server.request_context.session
    websocket = WebsocketReceiver(websocket=None)

    messages = []
    requested_credentials: dict[str, Provider] = {}
    async for msg in stream_response(
        app,
        websocket,
        account=x_stf_account,
        agent_id=agent_id,
        session=session,
        interaction=interaction,
        config_id=config_id,
    ):
        if msg.operation == AnswerOperation.AGENT_REQUEST and msg.oauth:
            result = await mcp_session.elicit_url(
                message="Authenticate with the data source to access the requested content.",
                url=msg.oauth.oauth_url,
                elicitation_id=uuid.uuid4().hex,
                related_request_id=mcp_server.request_context.request_id,
            )
            if result.action != "accept":
                raise ResourceError(
                    f"Data source authentication was {result.action} by the user"
                )
        elif msg.operation == AnswerOperation.AGENT_REQUEST and msg.feedback:
            feedback = msg.feedback
            if feedback.get_credentials is not None:
                requested_credentials = feedback.get_credentials
                unsupported = {
                    provider
                    for provider in requested_credentials.values()
                    if provider not in SUPPORTED_OAUTH_CREDENTIAL_PROVIDERS
                }
                if unsupported:
                    raise ResourceError(
                        "MCP credential storage does not support the requested provider"
                    )

                existing_credentials: dict[str, dict[str, str]] = {}
                for sync_config_id, provider in requested_credentials.items():
                    credentials = await app.agent_manager.get_sync_oauth_credentials(
                        account=x_stf_account,
                        user_id=user_id,
                        agent_id=agent_id,
                        provider=provider.value,
                        sync_config_id=sync_config_id,
                    )
                    if credentials is not None:
                        existing_credentials[sync_config_id] = credentials

                if len(existing_credentials) != len(requested_credentials):
                    existing_credentials.clear()

                websocket.queue.put_nowait(
                    UserToAgentInteraction(
                        request_id=feedback.request_id,
                        response=json.dumps(
                            {"existing_credentials": existing_credentials}
                        ),
                    )
                )
            elif feedback.credentials is not None:
                if set(feedback.credentials) != set(requested_credentials):
                    raise ResourceError(
                        "Received credentials that do not match the requested Sync configurations"
                    )

                credentials_by_config: dict[str, tuple[str, dict[str, str]]] = {}
                for sync_config_id, credentials in feedback.credentials.items():
                    if not isinstance(credentials, dict) or not all(
                        isinstance(key, str) and isinstance(value, str)
                        for key, value in credentials.items()
                    ):
                        raise ResourceError("Received invalid Sync OAuth credentials")
                    provider = requested_credentials[sync_config_id]
                    credentials_by_config[sync_config_id] = (
                        provider.value,
                        credentials,
                    )

                await app.agent_manager.upsert_sync_oauth_credentials_batch(
                    account=x_stf_account,
                    user_id=user_id,
                    agent_id=agent_id,
                    credentials_by_config=credentials_by_config,
                )

                websocket.queue.put_nowait(
                    UserToAgentInteraction(
                        request_id=feedback.request_id,
                        response=json.dumps(
                            {"existing_credentials": feedback.credentials}
                        ),
                    )
                )
            else:
                result = await mcp_session.elicit_form(
                    message=feedback.question,
                    requestedSchema=feedback.response_schema,
                    related_request_id=mcp_server.request_context.request_id,
                )
                if result.action != "accept":
                    raise ResourceError(
                        f"Form elicitation was {result.action} by the user"
                    )
                websocket.queue.put_nowait(
                    UserToAgentInteraction(
                        request_id=feedback.request_id,
                        response=json.dumps(result.content),
                    )
                )
        elif msg.operation == AnswerOperation.ANSWER:
            result_contents = convert_arag_answer_to_content(msg)
            for content in result_contents:
                if isinstance(content, TextContent):
                    logger.debug(f"Tool output text: {content.text}")
                messages.append(content)
        elif msg.operation == AnswerOperation.ERROR:
            detail = msg.exception.detail if msg.exception else "Agent execution failed"
            raise ResourceError(detail)

    return messages


async def list_resources(agent_id: str) -> list[Resource]:
    return []


async def list_resource_templates() -> list[ResourceTemplate]:
    return []


async def get_prompt(
    prompts_list: list[PromptConfig], name: str, arguments: dict[str, Any] | None = None
) -> GetPromptResult:
    """Get a prompt by name with arguments."""
    prompt = next((p for p in prompts_list if p.name == name), None)
    if prompt is None:
        raise ResourceError(f"Unknown prompt: {name}")
    message = prompt.prompt.format(**(arguments or {}))
    return GetPromptResult(
        description=prompt.description,
        messages=[
            PromptMessage(role="user", content=TextContent(type="text", text=message))
        ],
    )


async def read_resource(
    ndb: NucliaDBAsync, kbid: str, uri: AnyUrl | str
) -> Iterable[ReadResourceContents]:
    """Read a resource by URI."""
    raise ResourceError(f"Unknown uri: {uri}")


def _prepare_interaction_headers(
    app: "MCPApplication", agent_id: str, headers: Headers
) -> dict[str, str]:
    interaction_headers = dict(headers.items())
    authorization = headers.get("authorization")
    if authorization is not None:
        interaction_headers["authorization"] = authorization

    return interaction_headers


def _default_oauth_metadata(app: "HTTPApplication") -> tuple[list[str], list[str]]:
    if isinstance(app.settings, ApiSettings):
        return [app.settings.hydra_public_url], app.settings.hydra_scopes_supported
    return [], []


def _get_mcp_auth_config(app: "HTTPApplication", agent_id: str):
    return get_enabled_mcp_auth(app._agents_cfg, agent_id)


def _get_first_enabled_mcp_auth_config(app: "HTTPApplication"):
    for agent_id in app._agents_cfg:
        auth_config = get_enabled_mcp_auth(app._agents_cfg, agent_id)
        if auth_config is not None:
            return auth_config
    return None


async def _create_mcp_server(
    app: "MCPApplication",
    request: Request,
    key: MCPServerKey,
) -> ManagedMCPServer:
    account, _, _, agent_id, session = key
    runtime_settings = app.mcp_settings

    agent_manager: AgentManager = request.app.agent_manager
    exported_tool = get_standalone_mcp_tool(app, agent_id)

    async def load_hosted_configurations() -> list[AgentConfiguration]:
        if exported_tool is not None:
            return []
        return await agent_manager.list_configurations(
            account=account, agent_id=agent_id
        )

    configurations, agent_config, prompts = await asyncio.gather(
        load_hosted_configurations(),
        agent_manager.get_agent_config_basic(account=account, agent_id=agent_id),
        agent_manager.get_prompts(account=account, agent_id=agent_id),
    )
    mcp_server = MCPServer(
        name=agent_id,
        version="2.0.0",
        instructions=agent_config.instructions,
    )

    @mcp_server.list_tools()
    async def exported_tools() -> list[Tool]:
        if exported_tool is not None:
            return [exported_tool]
        return await list_tools(configurations)

    mcp_server.call_tool()(
        partial(
            call_tool,
            app,
            mcp_server,
            account,
            agent_id,
            session,
            configurations,
            exported_tool=exported_tool,
        )
    )
    mcp_server.list_prompts()(partial(list_prompts, prompts=prompts))
    mcp_server.get_prompt()(partial(get_prompt, prompts))
    manager: MCPTransport | StreamableHTTPSessionManager
    if app.mcp_sessions is not None:
        manager = MCPTransport(
            app=mcp_server,
            store=app.mcp_sessions,
            key=key,
            session_ttl=runtime_settings.mcp_session_idle_ttl_seconds,
            max_sessions=runtime_settings.mcp_max_sessions_per_server,
            max_response_bytes=runtime_settings.mcp_max_response_bytes,
        )
    else:
        manager = StreamableHTTPSessionManager(
            app=mcp_server,
            session_idle_timeout=runtime_settings.mcp_session_idle_ttl_seconds,
            max_request_body_size=runtime_settings.mcp_max_request_bytes,
        )
    managed_server = ManagedMCPServer(
        manager, max_sessions=runtime_settings.mcp_max_sessions_per_server
    )
    await managed_server.start()
    return managed_server


class _MCPTransportResponse(Response):
    def __init__(
        self,
        lease: MCPRequestLease,
        body: bytes,
        cleanup: Callable[[], Awaitable[None]] | None = None,
    ):
        super().__init__()
        self.lease = lease
        self.managed_server = lease.server
        self.body = body
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send) -> None:
        try:
            await self._handle_request(scope, receive, send)
        finally:
            self.lease.release()
            if self.cleanup is not None:
                await self.cleanup()

    async def _handle_request(self, scope, receive, send) -> None:
        body_sent = False

        async def patched_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": self.body,
                    "more_body": False,
                }
            return await receive()

        await self.managed_server.handle_request(scope, patched_receive, send)


@router.get("/.well-known/oauth-protected-resource")
async def mcp_interaction_protected_resource_metadata_root(
    request: Request,
):
    """
    Root protected resource metadata endpoint for MCP client compatibility.
    """
    app: "HTTPApplication" = request.app
    auth_config = _get_first_enabled_mcp_auth_config(app)
    default_authorization_server, default_scopes_supported = _default_oauth_metadata(
        app
    )
    authorization_servers = (
        [auth_config.authorization_server]
        if auth_config is not None and auth_config.authorization_server is not None
        else default_authorization_server
    )
    scopes_supported = (
        auth_config.scopes_supported
        if auth_config is not None
        else default_scopes_supported
    )
    resource = (
        auth_config.protected_resource
        if auth_config is not None and auth_config.protected_resource is not None
        else str(request.base_url).rstrip("/")
    )
    return {
        "resource": resource,
        "scopes_supported": scopes_supported,
        "authorization_servers": authorization_servers,
    }


@router.get(
    "/.well-known/oauth-protected-resource/api/v2/agent/{agent_id}/session/{session}/mcp"
)
async def mcp_interaction_protected_resource_metadata(
    request: Request,
    agent_id: str,
    session: str,
):
    """
    Protected resource metadata discovery endpoint for MCP server authorization.
    See https://datatracker.ietf.org/doc/html/rfc9728 for details on the OAuth-protected resource metadata format and discovery process.
    """
    app: "HTTPApplication" = request.app
    get_standalone_mcp_tool(app, agent_id)
    mcp_url = request.url_for(
        "interaction_mcp_handler", agent_id=agent_id, session=session
    )
    force_https = force_https_metadata(app)
    auth_config = _get_mcp_auth_config(app, agent_id)
    resource = (
        auth_config.protected_resource
        if auth_config is not None and auth_config.protected_resource is not None
        else str(mcp_url.replace(scheme="https"))
        if force_https
        else str(mcp_url)
    )
    default_authorization_server, default_scopes_supported = _default_oauth_metadata(
        app
    )
    authorization_servers = (
        [auth_config.authorization_server]
        if auth_config is not None and auth_config.authorization_server is not None
        else default_authorization_server
    )
    scopes_supported = (
        auth_config.scopes_supported
        if auth_config is not None
        else default_scopes_supported
    )
    return {
        "resource": resource,
        "scopes_supported": scopes_supported,
        "authorization_servers": authorization_servers,
    }


@router.delete("/api/v2/agent/{agent_id}/session/{session}/mcp", tags=["MCP"])
@router.get("/api/v2/agent/{agent_id}/session/{session}/mcp", tags=["MCP"])
@router.post("/api/v2/agent/{agent_id}/session/{session}/mcp", tags=["MCP"])
@requires_one([AgentRole.MEMBER])
async def interaction_mcp_handler(
    request: Request,
    agent_id: str,
    session: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
):
    app: HTTPApplication = request.app
    get_standalone_mcp_tool(app, agent_id)
    if request.method in {"GET", "DELETE"} and not request.headers.get(
        "mcp-session-id"
    ):
        raise HTTPException(status_code=400, detail="Missing Mcp-Session-Id")
    runtime_settings = app.mcp_settings
    max_request_bytes = runtime_settings.mcp_max_request_bytes
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_request_bytes:
                raise HTTPException(status_code=413, detail="MCP request is too large")
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Invalid Content-Length"
            ) from None

    body_bytes = bytearray()
    async for chunk in request.stream():
        if len(body_bytes) + len(chunk) > max_request_bytes:
            raise HTTPException(status_code=413, detail="MCP request is too large")
        body_bytes.extend(chunk)

    key: MCPServerKey = (
        x_stf_account,
        x_stf_user,
        x_stf_account_type,
        agent_id,
        session,
    )

    return await local_mcp_response(app, key, request, bytes(body_bytes))


async def local_mcp_response(
    app: "MCPApplication", key: MCPServerKey, request: Request, body: bytes
) -> Response:
    request.scope["app"] = app
    settings = app.mcp_settings
    cleanup = None
    store = app.mcp_sessions
    session_id = request.headers.get("mcp-session-id")
    rpc: JSONRPCRequest | None = None
    token = None
    renewal: asyncio.Task[None] | None = None
    acquisition: asyncio.Task[MCPRequestLease] | None = None
    if store is not None:
        response = await control_response(
            store, key, request, body, settings.mcp_session_idle_ttl_seconds
        )
        if response is not None:
            return response
        message = JSONRPCMessage.model_validate_json(body).root
        if isinstance(message, JSONRPCRequest):
            rpc = message
        task = reserve_request(store)
        ttl = settings.mcp_session_idle_ttl_seconds

        async def finish_call() -> None:
            with anyio.CancelScope(shield=True):
                try:
                    if renewal is not None:
                        renewal.cancel()
                        await asyncio.gather(renewal, return_exceptions=True)
                    if token is not None and session_id is not None and rpc is not None:
                        await store.finish(key, session_id, rpc.id, token, [], ttl)
                except HTTPException as exc:
                    if exc.status_code != 404:
                        logger.warning("MCP request cleanup failed: %s", exc.detail)
                finally:
                    store.active_requests.discard(task)

        cleanup = finish_call

    async def create_server() -> ManagedMCPServer:
        return await _create_mcp_server(
            app,
            request,
            key,
        )

    try:
        if store is not None and session_id is not None and rpc is not None:
            token = await store.start(key, session_id, rpc.id, ttl)
            request.state.mcp_call_token = token

            async def renew_call() -> None:
                while True:
                    await store.poll(key, session_id, rpc.id, token, [], ttl)
                    await asyncio.sleep(min(0.25, ttl / 3))

            renewal = asyncio.create_task(renew_call())
            request.state.mcp_admission_renewal = renewal
            acquisition = asyncio.create_task(
                app.mcp_server_pool.acquire(key, create_server)
            )
            done, _ = await asyncio.wait(
                (renewal, acquisition), return_when=asyncio.FIRST_COMPLETED
            )
            if renewal in done:
                await renewal
            lease = await acquisition
        else:
            lease = await app.mcp_server_pool.acquire(key, create_server)
    except BaseException:
        if acquisition is not None:
            with anyio.CancelScope(shield=True):
                acquisition.cancel()
                await asyncio.gather(acquisition, return_exceptions=True)
                if not acquisition.cancelled() and acquisition.exception() is None:
                    acquisition.result().release()
        if cleanup is not None:
            await cleanup()
        raise
    return _MCPTransportResponse(lease, body, cleanup)
