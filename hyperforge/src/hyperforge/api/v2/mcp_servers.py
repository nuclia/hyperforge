"""CRUD and Streamable HTTP runtime endpoints for first-class MCP Servers."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Annotated, Any, cast

import anyio
from fastapi import APIRouter, Header, HTTPException
from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as validate_json_schema
from mcp.server.fastmcp.exceptions import ResourceError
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
    TextContent,
    Tool,
)
from pydantic import BaseModel, BeforeValidator
from starlette.responses import Response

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
from hyperforge.api.models import (
    AccountRoles,
    AgentRole,
    InteractionRequest,
    StashRoles,
)
from hyperforge.api.request import HyperforgeApplication, Request
from hyperforge.api.settings import Settings as ApiSettings
from hyperforge.api.v2.interaction import WebsocketReceiver, stream_response
from hyperforge.api.v2.mcp_content import convert_arag_answer_to_content
from hyperforge.api.v2.mcp_interaction import (
    SUPPORTED_OAUTH_CREDENTIAL_PROVIDERS,
    _MCPTransportResponse,
    _prepare_interaction_headers,
)
from hyperforge.configure import create_toolkit_instance, validate_driver
from hyperforge.db import exceptions
from hyperforge.driver import DriverConfig
from hyperforge.harness_sdk import (
    HarnessEvent,
    HarnessEventType,
    HarnessTool,
    ToolCallContext,
    ToolkitRuntime,
)
from hyperforge.interaction import AnswerOperation, Provider
from hyperforge.llm import NoopNuaClient
from hyperforge.manager import Manager
from hyperforge.models import Context
from hyperforge.prompts import render_prompt_config
from hyperforge.pubsub import UserToAgentInteraction
from hyperforge.servers.models import (
    MCPAgentTool,
    MCPExposedToolkit,
    MCPServerCreate,
    MCPServerPrompt,
    MCPServerRecord,
    MCPServerUpdate,
    MCPToolPreview,
)
from hyperforge.standalone.oauth import force_https_metadata
from hyperforge.toolkits.common import RetrievalOutput

MCPApplication = HyperforgeApplication

router = APIRouter()


async def _handle_store_errors(awaitable: Any) -> Any:
    try:
        return await awaitable
    except exceptions.NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except exceptions.ConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except exceptions.InvalidTargetAgentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _evict_mcp_server(request: Request, account: str, server_id: str) -> None:
    pool = request.app.mcp_server_pool
    if pool is not None:
        await pool.remove_mcp_servers({server_id}, account=account)


# ---------------------------------------------------------------------------
# Direct Toolkit & Wrapped-Agent Runtime Helpers
# ---------------------------------------------------------------------------


class _DirectMCPToolAdapter:
    """Minimal AgentHarness duck-type used when invoking direct toolkit tools over MCP."""

    def __init__(
        self,
        *,
        manager: Manager,
        mcp_server: MCPServer,
        headers: dict[str, str],
        arguments: dict[str, Any],
        conversation_id: str,
    ) -> None:
        self.conversation_id = conversation_id
        self.model_client = None
        self.execution_context: dict[str, Any] = {
            "manager": manager,
            "drivers": manager.drivers,
            "headers": headers,
            "agent_context": {
                "arguments": dict(arguments),
                "rules": [],
                "history": [],
            },
        }
        self._mcp_server = mcp_server

    async def emit(
        self,
        event_type: HarnessEventType,
        payload: dict[str, Any],
        *,
        persist: bool = True,
        parent_call_id: str | None = None,
        turn_id: str | None = None,
    ) -> HarnessEvent:
        del persist, parent_call_id, turn_id
        if event_type == HarnessEventType.OAUTH_REQUESTED:
            oauth_url = payload.get("oauth_url")
            if isinstance(oauth_url, str) and oauth_url:
                mcp_session = self._mcp_server.request_context.session
                result = await mcp_session.elicit_url(
                    message="Authenticate with the data source to access the requested content.",
                    url=oauth_url,
                    elicitation_id=uuid.uuid4().hex,
                    related_request_id=self._mcp_server.request_context.request_id,
                )
                if result.action != "accept":
                    raise ResourceError(
                        f"Data source authentication was {result.action} by the user"
                    )
        return HarnessEvent(
            id=uuid.uuid4().hex,
            type=event_type,
            conversation_id=self.conversation_id,
            payload=payload,
        )

    async def request_feedback(
        self,
        *,
        question: str,
        response_schema: dict[str, Any],
        timeout_ms: int = 60_000,
        module: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> str | None:
        del timeout_ms, module, data
        mcp_session = self._mcp_server.request_context.session
        result = await mcp_session.elicit_form(
            message=question,
            requestedSchema=response_schema,
            related_request_id=self._mcp_server.request_context.request_id,
        )
        if result.action != "accept":
            raise ResourceError(f"Form elicitation was {result.action} by the user")
        return json.dumps(result.content)

    def record_usage(self, **kwargs: Any) -> None:
        del kwargs


def _serialize_direct_tool_output(
    output: Any,
) -> list[TextContent | ImageContent | EmbeddedResource]:
    contents: list[TextContent | ImageContent | EmbeddedResource] = []
    if isinstance(output, RetrievalOutput):
        texts: list[str] = []
        for raw_ctx in output.contexts:
            ctx = Context.model_validate(raw_ctx)
            if ctx.summary:
                texts.append(ctx.summary)
            for chunk in ctx.chunks:
                header = f"[{chunk.title}] " if chunk.title else ""
                if chunk.text:
                    texts.append(f"{header}{chunk.text}")
            for img in ctx.images.values():
                if img.b64encoded and img.content_type:
                    contents.append(
                        ImageContent(
                            type="image",
                            data=img.b64encoded,
                            mimeType=img.content_type,
                        )
                    )
        payload_text = "\n\n".join(texts) if texts else output.model_dump_json(indent=2)
        contents.insert(0, TextContent(type="text", text=payload_text))
        return contents

    if isinstance(output, BaseModel):
        return [
            TextContent(
                type="text",
                text=output.model_dump_json(indent=2),
            )
        ]
    if isinstance(output, str):
        return [TextContent(type="text", text=output)]
    return [
        TextContent(
            type="text",
            text=json.dumps(output, ensure_ascii=False, indent=2, default=str),
        )
    ]


async def _resolve_mcp_server_tools(
    app: "MCPApplication",
    account: str,
    record: MCPServerRecord,
) -> tuple[
    Manager,
    dict[str, HarnessTool[Any, Any]],
    dict[str, MCPAgentTool],
    list[Tool],
    list[MCPToolPreview],
    set[str],
]:
    agent_manager = app.agent_manager
    drivers_by_id: dict[str, DriverConfig[Any]] = {}
    dependent_agents: set[str] = set()

    for tk_cfg in record.toolkits:
        if tk_cfg.source_agent_id:
            dependent_agents.add(tk_cfg.source_agent_id)
            for drv in await agent_manager.get_drivers(account, tk_cfg.source_agent_id):
                drivers_by_id.setdefault(drv.identifier, drv)

    for drv in record.drivers:
        if isinstance(drv, DriverConfig):
            drivers_by_id[drv.identifier] = drv

    manager = await Manager.from_config(
        drivers=list(drivers_by_id.values()),
        nua=cast(Any, NoopNuaClient()),
        allow_private_network_endpoints=bool(
            app.settings and app.settings.allow_private_network_endpoints
        ),
    )

    runtime = ToolkitRuntime(
        drivers=manager.drivers,
        execution_context={"manager": manager, "drivers": manager.drivers},
    )

    direct_tools: dict[str, HarnessTool[Any, Any]] = {}
    agent_tools: dict[str, MCPAgentTool] = {}
    mcp_tools: list[Tool] = []
    previews: list[MCPToolPreview] = []
    seen_names: set[str] = set()

    try:
        for exposed_tk in record.toolkits:
            tk_config = exposed_tk.to_toolkit_config()
            tk_instance = await create_toolkit_instance(tk_config)
            await tk_instance.preload(runtime)
            prefix = f"{tk_instance.namespace}__" if tk_instance.namespace else ""
            for raw_tool in await tk_instance.build_tools():
                exposed_name = (
                    raw_tool.name
                    if not prefix or raw_tool.name.startswith(prefix)
                    else f"{prefix}{raw_tool.name}"
                )
                if not exposed_tk.is_tool_enabled(raw_tool.name, exposed_name):
                    continue
                if exposed_name in seen_names:
                    raise ValueError(
                        f"Duplicate exposed MCP tool name {exposed_name!r} on server {record.server_id!r}"
                    )
                seen_names.add(exposed_name)
                bound_tool = (
                    replace(raw_tool, name=exposed_name)
                    if exposed_name != raw_tool.name
                    else raw_tool
                )
                direct_tools[exposed_name] = bound_tool
                schema = bound_tool.parameters
                mcp_tools.append(
                    Tool(
                        name=exposed_name,
                        description=bound_tool.description,
                        inputSchema=schema,
                    )
                )
                previews.append(
                    MCPToolPreview(
                        name=exposed_name,
                        description=bound_tool.description,
                        input_schema=schema,
                        source_type="toolkit",
                        source_id=exposed_tk.effective_namespace(),
                    )
                )

        for wrapped in record.agent_tools:
            dependent_agents.add(wrapped.agent_id)
            if wrapped.tool_name in seen_names:
                raise ValueError(
                    f"Duplicate exposed MCP tool name {wrapped.tool_name!r} on server {record.server_id!r}"
                )
            seen_names.add(wrapped.tool_name)
            schema = wrapped.resolved_input_schema()
            description = wrapped.description
            if not description:
                try:
                    basic = await agent_manager.get_agent_config_basic(
                        account, wrapped.agent_id
                    )
                    description = basic.description or basic.title or wrapped.tool_name
                except exceptions.NotFoundError:
                    description = wrapped.tool_name
            agent_tools[wrapped.tool_name] = wrapped
            mcp_tools.append(
                Tool(
                    name=wrapped.tool_name,
                    description=description,
                    inputSchema=schema,
                )
            )
            previews.append(
                MCPToolPreview(
                    name=wrapped.tool_name,
                    description=description,
                    input_schema=schema,
                    source_type="agent",
                    source_id=wrapped.agent_id,
                )
            )
    except BaseException:
        await manager.aclose()
        raise

    return manager, direct_tools, agent_tools, mcp_tools, previews, dependent_agents


async def _call_wrapped_agent_tool(
    app: "MCPApplication",
    mcp_server: MCPServer,
    account: str,
    wrapped: MCPAgentTool,
    arguments: dict[str, Any],
    server_context_params: dict[str, str] | None = None,
) -> Sequence[TextContent | ImageContent | EmbeddedResource]:
    schema = wrapped.resolved_input_schema()
    effective_args = wrapped.apply_defaults(arguments)
    required = schema.get("required", [])
    for param_name in required:
        if param_name not in effective_args:
            raise ResourceError(f"Missing required parameter: {param_name}")
    try:
        validate_json_schema(effective_args, schema)
    except JsonSchemaValidationError as exc:
        raise ResourceError(
            f"Invalid arguments for {wrapped.tool_name}: {exc.message}"
        ) from exc

    current_request = mcp_server.request_context.request
    if not isinstance(current_request, Request):
        raise ResourceError("Current MCP HTTP request is unavailable")

    interaction_headers = _prepare_interaction_headers(
        app, wrapped.agent_id, current_request.headers
    )
    user_id = interaction_headers.get("x-stf-user")
    if not user_id:
        raise ResourceError("Authenticated user identity is required")

    if wrapped.session_mode == "ephemeral":
        target_session = "ephemeral"
    elif wrapped.session_mode == "fixed":
        target_session = wrapped.fixed_session_id or "default"
    else:
        target_session = current_request.headers.get("mcp-session-id") or "ephemeral"

    question = wrapped.render_question(
        {**(server_context_params or {}), **effective_args}
    )
    context_arguments = {
        **(server_context_params or {}),
        **wrapped.extract_context_arguments(effective_args),
    }
    interaction = InteractionRequest(
        question=question,
        headers=interaction_headers,
        arguments=context_arguments,
    )

    mcp_session = mcp_server.request_context.session
    websocket = WebsocketReceiver(websocket=None)
    messages: list[TextContent | ImageContent | EmbeddedResource] = []
    requested_credentials: dict[str, Provider] = {}

    async for msg in stream_response(
        app,
        websocket,
        account=account,
        agent_id=wrapped.agent_id,
        session=target_session,
        interaction=interaction,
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
                        account=account,
                        user_id=user_id,
                        agent_id=wrapped.agent_id,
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
                        isinstance(k, str) and isinstance(v, str)
                        for k, v in credentials.items()
                    ):
                        raise ResourceError("Received invalid Sync OAuth credentials")
                    provider = requested_credentials[sync_config_id]
                    credentials_by_config[sync_config_id] = (
                        provider.value,
                        credentials,
                    )
                await app.agent_manager.upsert_sync_oauth_credentials_batch(
                    account=account,
                    user_id=user_id,
                    agent_id=wrapped.agent_id,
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
            messages.extend(convert_arag_answer_to_content(msg))
        elif msg.operation == AnswerOperation.ERROR:
            detail = msg.exception.detail if msg.exception else "Agent execution failed"
            raise ResourceError(detail)

    return messages


async def _dispatch_mcp_server_tool(
    app: "MCPApplication",
    mcp_server: MCPServer,
    account: str,
    server_id: str,
    manager: Manager,
    direct_tools: dict[str, HarnessTool[Any, Any]],
    agent_tools: dict[str, MCPAgentTool],
    server_context_params: dict[str, str],
    name: str,
    arguments: dict[str, Any] | None,
) -> Sequence[TextContent | ImageContent | EmbeddedResource]:
    call_args = dict(arguments or {})
    if name in direct_tools:
        bound_tool = direct_tools[name]
        current_request = mcp_server.request_context.request
        headers = (
            dict(current_request.headers.items())
            if isinstance(current_request, Request)
            else {}
        )
        conv_id = headers.get("mcp-session-id") or f"mcp-{server_id}"
        adapter = _DirectMCPToolAdapter(
            manager=manager,
            mcp_server=mcp_server,
            headers=headers,
            arguments={**server_context_params, **call_args},
            conversation_id=conv_id,
        )
        try:
            output = await bound_tool.execute(
                ToolCallContext(
                    harness=cast(Any, adapter),
                    name=name,
                    id=uuid.uuid4().hex,
                ),
                call_args,
            )
        except ValueError as exc:
            raise ResourceError(str(exc)) from exc
        return _serialize_direct_tool_output(output)

    if name in agent_tools:
        return await _call_wrapped_agent_tool(
            app,
            mcp_server,
            account=account,
            wrapped=agent_tools[name],
            arguments=call_args,
            server_context_params=server_context_params,
        )

    raise ResourceError(f"Unknown tool: {name}")


async def _list_server_prompts(prompts: list[MCPServerPrompt]) -> list[Prompt]:
    return [
        Prompt(
            name=p.name,
            description=p.description,
            arguments=(
                [a.model_dump(exclude_none=True) for a in p.arguments]  # type: ignore[misc]
                if p.arguments is not None
                else None
            ),
        )
        for p in prompts
    ]


async def _get_server_prompt(
    prompts: list[MCPServerPrompt],
    server_context_params: dict[str, str],
    name: str,
    arguments: dict[str, Any] | None = None,
) -> GetPromptResult:
    prompt = next((p for p in prompts if p.name == name), None)
    if prompt is None:
        raise ResourceError(f"Unknown prompt: {name}")
    merged_args = {**server_context_params, **(arguments or {})}
    try:
        rendered = render_prompt_config(prompt, merged_args)
    except (ValueError, KeyError) as exc:
        raise ResourceError(str(exc)) from exc
    return GetPromptResult(
        description=prompt.description,
        messages=[
            PromptMessage(role="user", content=TextContent(type="text", text=rendered))
        ],
    )


async def _create_configured_mcp_server(
    app: "MCPApplication",
    account: str,
    server_id: str,
    key: MCPServerKey,
) -> ManagedMCPServer:
    runtime_settings = app.mcp_settings
    record = await app.agent_manager.server_store.get_mcp_server(
        account, server_id, redact_drivers=False
    )
    if not record.enabled:
        raise HTTPException(status_code=404, detail="MCP server is disabled")

    (
        driver_manager,
        direct_tools,
        agent_tools,
        mcp_tools,
        _,
        dependent_agents,
    ) = await _resolve_mcp_server_tools(app, account, record)

    mcp_server = MCPServer(
        name=record.name or server_id,
        version=record.version,
        instructions=record.instructions or record.description,
    )

    @mcp_server.list_tools()
    async def list_tools_handler() -> list[Tool]:
        return list(mcp_tools)

    server_context_params = record.injected_context_parameters()

    mcp_server.call_tool()(
        partial(
            _dispatch_mcp_server_tool,
            app,
            mcp_server,
            account,
            server_id,
            driver_manager,
            direct_tools,
            agent_tools,
            server_context_params,
        )
    )
    mcp_server.list_prompts()(partial(_list_server_prompts, record.prompts))
    mcp_server.get_prompt()(
        partial(_get_server_prompt, record.prompts, server_context_params)
    )

    transport_manager: MCPTransport | StreamableHTTPSessionManager
    if app.mcp_sessions is not None:
        transport_manager = MCPTransport(
            app=mcp_server,
            store=app.mcp_sessions,
            key=key,
            session_ttl=runtime_settings.mcp_session_idle_ttl_seconds,
            max_sessions=runtime_settings.mcp_max_sessions_per_server,
            max_response_bytes=runtime_settings.mcp_max_response_bytes,
        )
    else:
        transport_manager = StreamableHTTPSessionManager(
            app=mcp_server,
            session_idle_timeout=runtime_settings.mcp_session_idle_ttl_seconds,
            max_request_body_size=runtime_settings.mcp_max_request_bytes,
        )

    managed_server = ManagedMCPServer(
        transport_manager,
        max_sessions=runtime_settings.mcp_max_sessions_per_server,
        on_close=driver_manager.aclose,
        dependent_agent_ids=dependent_agents,
    )
    try:
        await managed_server.start()
    except BaseException:
        await driver_manager.aclose()
        raise
    return managed_server


# ---------------------------------------------------------------------------
# CRUD Routes
# ---------------------------------------------------------------------------


@router.get(
    "/api/v2/mcp-servers",
    description="List MCP Servers in Account",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def list_mcp_servers(
    request: Request,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[MCPServerRecord]:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.list_mcp_servers(x_stf_account, redact_drivers=True)
    )


@router.post(
    "/api/v2/mcp-servers",
    status_code=201,
    description="Create MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def create_mcp_server(
    request: Request,
    item: MCPServerCreate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(store.create_mcp_server(x_stf_account, item))


@router.get(
    "/api/v2/mcp-servers/{server_id}",
    description="Get MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def get_mcp_server(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    return await _handle_store_errors(
        store.get_mcp_server(x_stf_account, server_id, redact_drivers=True)
    )


@router.put(
    "/api/v2/mcp-servers/{server_id}",
    description="Update MCP Server",
    tags=["MCP Servers"],
)
@router.patch(
    "/api/v2/mcp-servers/{server_id}",
    description="Patch MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_mcp_server(
    request: Request,
    server_id: str,
    item: MCPServerUpdate,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.update_mcp_server(x_stf_account, server_id, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.delete(
    "/api/v2/mcp-servers/{server_id}",
    description="Delete MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_mcp_server(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> dict[str, str]:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    await _handle_store_errors(store.delete_mcp_server(x_stf_account, server_id))
    await _evict_mcp_server(request, x_stf_account, server_id)
    return {"status": "deleted", "server_id": server_id}


@router.get(
    "/api/v2/mcp-servers/{server_id}/tools",
    description="Preview Resolved Tools Exposed by MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def preview_mcp_server_tools(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> list[MCPToolPreview]:
    del x_stf_user, x_stf_account_type
    app: "MCPApplication" = request.app
    record = await _handle_store_errors(
        app.agent_manager.server_store.get_mcp_server(
            x_stf_account, server_id, redact_drivers=False
        )
    )
    manager, _, _, _, previews, _ = await _handle_store_errors(
        _resolve_mcp_server_tools(app, x_stf_account, record)
    )
    await manager.aclose()
    return previews


# Sub-resource routes: Prompts
@router.post(
    "/api/v2/mcp-servers/{server_id}/prompts",
    description="Add Prompt to MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def add_mcp_server_prompt(
    request: Request,
    server_id: str,
    item: MCPServerPrompt,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.add_mcp_prompt(x_stf_account, server_id, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.patch(
    "/api/v2/mcp-servers/{server_id}/prompts/{prompt_id_or_name}",
    description="Update Prompt on MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_mcp_server_prompt(
    request: Request,
    server_id: str,
    prompt_id_or_name: str,
    item: MCPServerPrompt,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.update_mcp_prompt(x_stf_account, server_id, prompt_id_or_name, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.delete(
    "/api/v2/mcp-servers/{server_id}/prompts/{prompt_id_or_name}",
    description="Delete Prompt from MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_mcp_server_prompt(
    request: Request,
    server_id: str,
    prompt_id_or_name: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.delete_mcp_prompt(x_stf_account, server_id, prompt_id_or_name)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


# Sub-resource routes: Toolkits
@router.post(
    "/api/v2/mcp-servers/{server_id}/toolkits",
    description="Attach Exposed Toolkit to MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def add_mcp_server_toolkit(
    request: Request,
    server_id: str,
    item: MCPExposedToolkit,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.add_mcp_toolkit(x_stf_account, server_id, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.patch(
    "/api/v2/mcp-servers/{server_id}/toolkits/{toolkit_id_or_ns}",
    description="Update Exposed Toolkit on MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_mcp_server_toolkit(
    request: Request,
    server_id: str,
    toolkit_id_or_ns: str,
    item: MCPExposedToolkit,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.update_mcp_toolkit(x_stf_account, server_id, toolkit_id_or_ns, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.delete(
    "/api/v2/mcp-servers/{server_id}/toolkits/{toolkit_id_or_ns}",
    description="Delete Exposed Toolkit from MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_mcp_server_toolkit(
    request: Request,
    server_id: str,
    toolkit_id_or_ns: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.delete_mcp_toolkit(x_stf_account, server_id, toolkit_id_or_ns)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


# Sub-resource routes: Wrapped Agent Tools
@router.post(
    "/api/v2/mcp-servers/{server_id}/agent-tools",
    description="Attach Wrapped Agent Tool to MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def add_mcp_server_agent_tool(
    request: Request,
    server_id: str,
    item: MCPAgentTool,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.add_mcp_agent_tool(x_stf_account, server_id, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.patch(
    "/api/v2/mcp-servers/{server_id}/agent-tools/{tool_id_or_name}",
    description="Update Wrapped Agent Tool on MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def update_mcp_server_agent_tool(
    request: Request,
    server_id: str,
    tool_id_or_name: str,
    item: MCPAgentTool,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.update_mcp_agent_tool(x_stf_account, server_id, tool_id_or_name, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.delete(
    "/api/v2/mcp-servers/{server_id}/agent-tools/{tool_id_or_name}",
    description="Delete Wrapped Agent Tool from MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_mcp_server_agent_tool(
    request: Request,
    server_id: str,
    tool_id_or_name: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.delete_mcp_agent_tool(x_stf_account, server_id, tool_id_or_name)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


# Sub-resource routes: Server-Scoped Drivers
@router.post(
    "/api/v2/mcp-servers/{server_id}/drivers",
    description="Add Driver to MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def add_mcp_server_driver(
    request: Request,
    server_id: str,
    item: Annotated[DriverConfig[Any], BeforeValidator(validate_driver)],
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.add_mcp_driver(x_stf_account, server_id, item)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


@router.delete(
    "/api/v2/mcp-servers/{server_id}/drivers/{driver_id_or_identifier}",
    description="Delete Driver from MCP Server",
    tags=["MCP Servers"],
)
@requires_one([StashRoles.OWNER, AccountRoles.OWNER])
async def delete_mcp_server_driver(
    request: Request,
    server_id: str,
    driver_id_or_identifier: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> MCPServerRecord:
    del x_stf_user, x_stf_account_type
    store = request.app.agent_manager.server_store
    updated = await _handle_store_errors(
        store.delete_mcp_driver(x_stf_account, server_id, driver_id_or_identifier)
    )
    await _evict_mcp_server(request, x_stf_account, server_id)
    return updated


# ---------------------------------------------------------------------------
# OAuth Metadata & Streamable HTTP Consumption Routes
# ---------------------------------------------------------------------------


@router.get(
    "/.well-known/oauth-protected-resource/api/v2/mcp-servers/{server_id}/mcp",
    tags=["MCP Servers"],
)
async def mcp_server_protected_resource_metadata(
    request: Request,
    server_id: str,
) -> dict[str, Any]:
    app = request.app
    mcp_url = request.url_for("mcp_server_transport_handler", server_id=server_id)
    force_https = force_https_metadata(app)
    resource = str(mcp_url.replace(scheme="https")) if force_https else str(mcp_url)
    authorization_servers: list[str] = []
    scopes_supported: list[str] = []
    if isinstance(app.settings, ApiSettings):
        authorization_servers = [app.settings.hydra_public_url]
        scopes_supported = list(app.settings.hydra_scopes_supported)
    return {
        "resource": resource,
        "scopes_supported": scopes_supported,
        "authorization_servers": authorization_servers,
    }


@router.delete("/api/v2/mcp-servers/{server_id}/mcp", tags=["MCP Servers"])
@router.get("/api/v2/mcp-servers/{server_id}/mcp", tags=["MCP Servers"])
@router.post("/api/v2/mcp-servers/{server_id}/mcp", tags=["MCP Servers"])
@requires_one(
    [
        AgentRole.MEMBER,
        StashRoles.MEMBER,
        StashRoles.OWNER,
        AccountRoles.MEMBER,
        AccountRoles.OWNER,
    ]
)
async def mcp_server_transport_handler(
    request: Request,
    server_id: str,
    x_stf_user: Annotated[str, Header(include_in_schema=False)],
    x_stf_account: Annotated[str, Header(include_in_schema=False)],
    x_stf_account_type: Annotated[str, Header(include_in_schema=False)],
) -> Response:
    app: "MCPApplication" = request.app
    record = await _handle_store_errors(
        app.agent_manager.server_store.get_mcp_server(
            x_stf_account, server_id, redact_drivers=True
        )
    )
    if not record.enabled:
        raise HTTPException(status_code=404, detail="MCP server is disabled")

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
    body = bytes(body_bytes)

    key: MCPServerKey = (
        x_stf_account,
        x_stf_user,
        x_stf_account_type,
        f"mcp_server:{server_id}",
        "server",
    )

    request.scope["app"] = app
    cleanup = None
    store = app.mcp_sessions
    session_id = request.headers.get("mcp-session-id")
    rpc: JSONRPCRequest | None = None
    token = None
    renewal: asyncio.Task[None] | None = None
    acquisition: asyncio.Task[MCPRequestLease] | None = None

    if store is not None:
        response = await control_response(
            store, key, request, body, runtime_settings.mcp_session_idle_ttl_seconds
        )
        if response is not None:
            return response
        message = JSONRPCMessage.model_validate_json(body).root
        if isinstance(message, JSONRPCRequest):
            rpc = message
        task = reserve_request(store)
        ttl = runtime_settings.mcp_session_idle_ttl_seconds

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
        return await _create_configured_mcp_server(app, x_stf_account, server_id, key)

    pool = app.mcp_server_pool
    if pool is None:
        raise HTTPException(
            status_code=503, detail="MCP server pool is not initialized"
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
            acquisition = asyncio.create_task(pool.acquire(key, create_server))
            done, _ = await asyncio.wait(
                (renewal, acquisition), return_when=asyncio.FIRST_COMPLETED
            )
            if renewal in done:
                await renewal
            lease = await acquisition
        else:
            lease = await pool.acquire(key, create_server)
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
