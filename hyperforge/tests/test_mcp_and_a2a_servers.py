"""Tests for first-class MCP Servers and A2A Servers CRUD and runtime consumption."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import uvicorn
from a2a.types import a2a_pb2
from httpx import AsyncClient
from hyperforge_a2a.client import (
    ResponseTextAccumulator,
    build_a2a_client,
    build_send_request,
    fetch_agent_card,
)
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import TextContent
from pydantic import BaseModel
from sse_starlette.sse import AppStatus

from hyperforge.configure import GLOBAL_REGISTRY, ToolkitRegistry
from hyperforge.db import exceptions
from hyperforge.db.servers import InMemoryServerStore, PostgresServerStore
from hyperforge.harness import HarnessAgent, HarnessAgentConfig
from hyperforge.harness_sdk import (
    BaseToolkit,
    HarnessMessage,
    HarnessTool,
    ModelClient,
    ModelDelta,
    ToolCallContext,
    ToolkitConfig,
    tool,
)
from hyperforge.manager import Manager
from hyperforge.memory.memory import BaseSessionMemory
from hyperforge.models import MemoryConfig, Rules
from hyperforge.prompts import PromptArgument
from hyperforge.servers import (
    A2AServerCreate,
    A2AServerSkill,
    MCPAgentTool,
    MCPAgentToolParameter,
    MCPExposedToolkit,
    MCPServerCreate,
    MCPServerPrompt,
)
from hyperforge.standalone.app import StandaloneApplication
from hyperforge.standalone.config import StandaloneConfig
from hyperforge.standalone.settings import StandaloneSettings

# ---------------------------------------------------------------------------
# Test Toolkit Fixture for Direct MCP Toolkit Exposure + Tool Filtering
# ---------------------------------------------------------------------------


class _CalcToolkitConfig(ToolkitConfig):
    toolkit: str = "test_calc"
    multiplier: int = 2


class _CalcInput(BaseModel):
    x: int
    y: int = 1


class _CalcOutput(BaseModel):
    result: int


class _CalcToolkit(BaseToolkit[_CalcToolkitConfig]):
    toolkit_id = "test_calc"

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        mult = self.config.multiplier

        @tool(name="add", description="Add x and y.")
        async def add(ctx: ToolCallContext, val: _CalcInput) -> _CalcOutput:
            del ctx
            return _CalcOutput(result=val.x + val.y)

        @tool(name="scale", description="Multiply x by configured multiplier.")
        async def scale(ctx: ToolCallContext, val: _CalcInput) -> _CalcOutput:
            del ctx
            return _CalcOutput(result=val.x * mult)

        @tool(name="secret_op", description="Internal tool that can be disabled.")
        async def secret_op(ctx: ToolCallContext, val: _CalcInput) -> _CalcOutput:
            del ctx
            return _CalcOutput(result=-999)

        return [add, scale, secret_op]


def _register_calc_toolkit() -> None:
    GLOBAL_REGISTRY.toolkits["test_calc"] = ToolkitRegistry(
        id="test_calc",
        title="Test Calculator Toolkit",
        description="Test toolkit for MCP server filtering tests.",
        klass=_CalcToolkit,
        config_schema=_CalcToolkitConfig,
    )


# ---------------------------------------------------------------------------
# 1. Domain Models & HarnessAgent Context-Loop Parameter Injection Tests
# ---------------------------------------------------------------------------


def test_mcp_agent_tool_schema_and_context_mapping() -> None:
    wrapped = MCPAgentTool(
        tool_name="triage_ticket",
        description="Triage a customer ticket",
        agent_id="support-agent",
        parameters=[
            MCPAgentToolParameter(
                name="summary", type="string", description="Ticket summary"
            ),
            MCPAgentToolParameter(
                name="severity",
                type="string",
                required=False,
                default="medium",
                enum=["low", "medium", "high"],
            ),
            MCPAgentToolParameter(
                name="tags",
                type="array",
                required=False,
                items={"type": "string"},
            ),
            MCPAgentToolParameter(
                name="internal_trace",
                type="string",
                required=False,
            ),
        ],
        question_template="Triage ticket ({{ severity }}): {{ summary }}",
        context_mapping="selected",
        context_parameters=["severity", "tags"],
    )

    schema = wrapped.resolved_input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["summary"]
    assert schema["properties"]["severity"]["enum"] == ["low", "medium", "high"]
    assert schema["properties"]["severity"]["default"] == "medium"

    raw_args = {
        "summary": "Login 500 error",
        "tags": ["auth", "prod"],
        "internal_trace": "span-99",
    }
    ctx_args = wrapped.extract_context_arguments(raw_args)
    assert ctx_args == {
        "severity": "medium",
        "tags": '["auth", "prod"]',
    }
    assert (
        wrapped.render_question(raw_args) == "Triage ticket (medium): Login 500 error"
    )


def test_mcp_exposed_toolkit_filtering() -> None:
    tk_allow = MCPExposedToolkit(
        toolkit="test_calc",
        namespace="math",
        enabled_tools=["add", "math__scale"],
        disabled_tools=["scale"],
    )
    assert tk_allow.is_tool_enabled("add", "math__add") is True
    # Denylist wins over allowlist
    assert tk_allow.is_tool_enabled("scale", "math__scale") is False
    assert tk_allow.is_tool_enabled("secret_op", "math__secret_op") is False


@pytest.mark.parametrize(
    "entrypoint_import",
    [
        "from hyperforge.standalone import run",
        "from hyperforge.a2a import run",
        "from hyperforge.api import commands",
        "from hyperforge.server import run",
    ],
)
def test_cli_entrypoints_import_without_circular_imports(
    entrypoint_import: str,
) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", entrypoint_import],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.asyncio
async def test_harness_agent_loop_injects_context_parameters_into_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_messages: list[HarnessMessage] = []

    class _InspectingModelClient(ModelClient):
        async def stream(
            self,
            *,
            model: str,
            reasoning_effort: str | None,
            messages: list[HarnessMessage],
            tools: list[HarnessTool[Any, Any]],
            execution_context: dict[str, Any],
        ) -> AsyncIterator[ModelDelta]:
            del model, reasoning_effort, tools
            captured_messages.extend(messages)
            agent_ctx = execution_context["agent_context"]
            assert agent_ctx["arguments"]["department"] == "finance"
            yield ModelDelta(
                text="Processed for finance", input_tokens=10, output_tokens=5
            )

    monkeypatch.setattr(
        "hyperforge.harness.agent.NucliaModelClient",
        lambda *_args, **_kwargs: _InspectingModelClient(),
    )

    cfg = HarnessAgentConfig(
        execution_mode="loop",
        model="test-model",
        system_prompt="You are a domain assistant.",
    )
    agent = await HarnessAgent.from_config_class(cfg)
    manager = Manager()
    manager.nua = MagicMock()

    session = BaseSessionMemory.from_config(
        MemoryConfig(), agent_id="fin-agent", config_id="default", rules=Rules()
    )
    session.init("sess-loop")
    memory = session.start_question(
        "Summarize Q4 budget",
        arguments={
            "department": "finance",
            "filters": '["approved", "2026"]',
        },
    )

    await agent(memory, manager)

    assert memory.final_answer == "Processed for finance"
    system_msgs = [m.content for m in captured_messages if m.role == "system"]
    assert any("<CONTEXT_PARAMETERS>" in str(m) for m in system_msgs)
    assert any('"department": "finance"' in str(m) for m in system_msgs)
    assert any('"approved"' in str(m) for m in system_msgs)


# ---------------------------------------------------------------------------
# 2. Store Unit Tests (InMemoryServerStore & PostgresServerStore)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_memory_server_store_multi_tenant_and_validation() -> None:
    _register_calc_toolkit()
    valid_agents = {("acct-a", "agent-1"), ("acct-a", "agent-2"), ("acct-b", "agent-1")}

    async def ensure_exists(account: str, agent_id: str) -> None:
        if (account, agent_id) not in valid_agents:
            raise exceptions.NotFoundError("not found")

    store = InMemoryServerStore(ensure_exists)

    s1 = await store.create_mcp_server(
        "acct-a",
        MCPServerCreate(
            name="Engineering Tools",
            prompts=[
                MCPServerPrompt(
                    name="review",
                    description="Code review prompt",
                    prompt="Review {{ repo }}",
                    arguments=[PromptArgument(name="repo", required=True)],
                )
            ],
            toolkits=[MCPExposedToolkit(toolkit="test_calc", namespace="calc")],
            agent_tools=[
                MCPAgentTool(
                    tool_name="ask_eng",
                    description="Ask engineering agent",
                    agent_id="agent-1",
                )
            ],
        ),
    )
    assert s1.server_id == "engineering-tools"

    # Duplicate server_id in same account -> ConflictError; allowed in different account
    with pytest.raises(exceptions.ConflictError):
        await store.create_mcp_server(
            "acct-a", MCPServerCreate(server_id="engineering-tools", name="Dup")
        )
    s_other = await store.create_mcp_server(
        "acct-b", MCPServerCreate(server_id="engineering-tools", name="Acct B Tools")
    )
    assert s_other.account == "acct-b"
    assert len(await store.list_mcp_servers("acct-a")) == 1
    assert len(await store.list_mcp_servers("acct-b")) == 1

    # Invalid target agent rejected
    with pytest.raises(exceptions.InvalidTargetAgentError):
        await store.add_mcp_agent_tool(
            "acct-a",
            "engineering-tools",
            MCPAgentTool(
                tool_name="bad_agent",
                description="Missing agent",
                agent_id="nonexistent",
            ),
        )

    # A2A multi-server & skill lifecycle
    a2a = await store.create_a2a_server(
        "acct-a",
        A2AServerCreate(
            server_id="mesh-1",
            name="Enterprise Mesh",
            default_skill_id="s1",
            skills=[
                A2AServerSkill(id="s1", agent_id="agent-1"),
                A2AServerSkill(id="s2", agent_id="agent-2", enabled=False),
            ],
        ),
    )
    assert len(a2a.skills) == 2
    after_del = await store.delete_a2a_skill("acct-a", "mesh-1", "s1")
    # Deleting the default skill clears default_skill_id automatically
    assert after_del.default_skill_id is None
    assert [s.id for s in after_del.skills] == ["s2"]


@pytest.mark.asyncio
async def test_postgres_server_store_executes_transactional_queries() -> None:
    _register_calc_toolkit()
    mcp_rows: dict[tuple[str, str], dict[str, Any]] = {}
    a2a_rows: dict[tuple[str, str], dict[str, Any]] = {}

    class _Tx:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *args: Any) -> None:
            return None

    db = MagicMock()
    db.transaction.return_value = _Tx()

    async def fake_fetch_one(stmt: Any) -> dict[str, Any] | None:
        sql = str(stmt)
        params = stmt.compile().params
        vals = list(params.values())
        if "FROM mcp_servers" in sql and len(vals) >= 2:
            return mcp_rows.get((vals[0], vals[1]))
        if "FROM a2a_servers" in sql and len(vals) >= 2:
            return a2a_rows.get((vals[0], vals[1]))
        return None

    async def fake_fetch_all(stmt: Any) -> list[dict[str, Any]]:
        del stmt
        return []

    async def fake_execute(stmt: Any) -> None:
        table_name = getattr(getattr(stmt, "table", None), "name", "")
        params = stmt.compile().params
        if table_name == "mcp_servers" and "INSERT" in str(stmt):
            mcp_rows[(params["account"], params["server_id"])] = dict(params)
        elif table_name == "a2a_servers" and "INSERT" in str(stmt):
            a2a_rows[(params["account"], params["server_id"])] = dict(params)

    db.fetch_one = AsyncMock(side_effect=fake_fetch_one)
    db.fetch_all = AsyncMock(side_effect=fake_fetch_all)
    db.execute = AsyncMock(side_effect=fake_execute)

    store = PostgresServerStore(db, AsyncMock(return_value=None))
    created_mcp = await store.create_mcp_server(
        "nuclia", MCPServerCreate(server_id="pg-mcp", name="PG MCP")
    )
    assert created_mcp.server_id == "pg-mcp"
    created_a2a = await store.create_a2a_server(
        "nuclia", A2AServerCreate(server_id="pg-a2a", name="PG A2A")
    )
    assert created_a2a.server_id == "pg-a2a"


# ---------------------------------------------------------------------------
# 3. End-to-End API + Consumption Tests (Multiple MCP Servers & Multiple A2A Servers)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multiple_mcp_and_a2a_servers_end_to_end(tmp_path: Any) -> None:
    AppStatus.should_exit_event = None
    _register_calc_toolkit()

    # Define two distinct agents in StandaloneApplication:
    # 1. `billing_agent`: inspects context parameters sent by wrapped MCP tool / A2A skill
    # 2. `tech_agent`: echoes technical diagnostics + question
    billing_code = (
        "args = agent_context['arguments']\n"
        "tier = args.get('customer_tier', 'standard')\n"
        "region = args.get('region', 'global')\n"
        "secret_leaked = 'yes' if 'internal_note' in args else 'no'\n"
        "q = agent_context['question']\n"
        "output({'answer': f'Billing[{tier}/{region}|leaked={secret_leaked}]: {q}', 'is_answered': True})"
    )
    tech_code = (
        "args = agent_context['arguments']\n"
        "component = args.get('component', 'core')\n"
        "env_name = args.get('environment', 'unset')\n"
        "q = agent_context['question']\n"
        "output({'answer': f'Tech[{component}@{env_name}]: {q}', 'is_answered': True})"
    )

    agents = StandaloneConfig.validate_python(
        {
            "billing_agent": {
                "title": "Billing Specialist",
                "description": "Handles invoices, plans, and refunds.",
                "execution_mode": "code",
                "code": billing_code,
            },
            "tech_agent": {
                "title": "Technical Support Specialist",
                "description": "Diagnoses API and SDK issues.",
                "execution_mode": "code",
                "code": tech_code,
            },
        }
    )
    settings = StandaloneSettings(
        agents_config=tmp_path / "agents.json",
        static_folder=str(tmp_path / "static"),
    )
    app = StandaloneApplication(agents, settings)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0))
    server.config.load()
    server.lifespan = server.config.lifespan_class(server.config)
    await server.startup()

    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        api_base = f"http://127.0.0.1:{port}"

        async with AsyncClient(base_url=api_base) as api:
            # ---------------------------------------------------------------
            # Part A: Create & Maintain Multiple MCP Servers + Consume via MCP
            # ---------------------------------------------------------------
            mcp_1_resp = await api.post(
                "/api/v2/mcp-servers",
                json={
                    "server_id": "customer-ops",
                    "name": "Customer Operations MCP",
                    "instructions": "Use billing_lookup for billing questions and calc__add for totals.",
                    "prompts": [
                        {
                            "name": "escalation_template",
                            "description": "Draft an escalation note",
                            "prompt": "Escalate {{ issue }} for account {{ account_name }}",
                            "arguments": [
                                {"name": "issue", "required": True},
                                {"name": "account_name", "required": True},
                            ],
                        }
                    ],
                    "toolkits": [
                        {
                            "toolkit": "test_calc",
                            "namespace": "calc",
                            "config": {"multiplier": 10},
                            "enabled_tools": ["add", "scale"],
                            "disabled_tools": ["secret_op"],
                        }
                    ],
                    "agent_tools": [
                        {
                            "tool_name": "billing_lookup",
                            "description": "Run the billing specialist with structured context parameters",
                            "agent_id": "billing_agent",
                            "parameters": [
                                {
                                    "name": "question",
                                    "type": "string",
                                    "description": "Billing question",
                                    "required": True,
                                },
                                {
                                    "name": "customer_tier",
                                    "type": "string",
                                    "required": False,
                                    "default": "enterprise",
                                },
                                {
                                    "name": "region",
                                    "type": "string",
                                    "required": True,
                                },
                                {
                                    "name": "internal_note",
                                    "type": "string",
                                    "required": False,
                                },
                            ],
                            "question_template": "Resolve billing issue: {{ question }}",
                            "context_mapping": "selected",
                            "context_parameters": ["customer_tier", "region"],
                            "session_mode": "ephemeral",
                        }
                    ],
                },
            )
            assert mcp_1_resp.status_code == 201, mcp_1_resp.text

            mcp_2_resp = await api.post(
                "/api/v2/mcp-servers",
                json={
                    "server_id": "engineering-ops",
                    "name": "Engineering MCP",
                    "parameters": [
                        {
                            "name": "environment",
                            "value": "prod-eu",
                            "description": "Target deployment cluster",
                            "inject_in_context": True,
                        },
                        {
                            "name": "hidden_server_param",
                            "value": "secret",
                            "inject_in_context": False,
                        },
                    ],
                    "agent_tools": [
                        {
                            "tool_name": "diagnose_tech",
                            "description": "Diagnose technical problem",
                            "agent_id": "tech_agent",
                            "parameters": [
                                {"name": "query", "type": "string", "required": True},
                                {
                                    "name": "component",
                                    "type": "string",
                                    "required": False,
                                    "default": "sdk",
                                },
                            ],
                        }
                    ],
                },
            )
            assert mcp_2_resp.status_code == 201, mcp_2_resp.text

            # List both MCP servers
            listed_mcp = (await api.get("/api/v2/mcp-servers")).json()
            assert [s["server_id"] for s in listed_mcp] == [
                "customer-ops",
                "engineering-ops",
            ]

            # Preview resolved tools on customer-ops
            preview_resp = await api.get("/api/v2/mcp-servers/customer-ops/tools")
            assert preview_resp.status_code == 200
            assert [t["name"] for t in preview_resp.json()] == [
                "calc__add",
                "calc__scale",
                "billing_lookup",
            ]

            # OAuth protected resource discovery works for the server
            oauth_meta = await api.get(
                "/.well-known/oauth-protected-resource/api/v2/mcp-servers/customer-ops/mcp"
            )
            assert oauth_meta.status_code == 200
            assert oauth_meta.json()["resource"].endswith(
                "/api/v2/mcp-servers/customer-ops/mcp"
            )

            # Consume MCP Server #1 (`customer-ops`) via real MCP ClientSession
            async with (
                asyncio.timeout(10),
                streamable_http_client(
                    f"{api_base}/api/v2/mcp-servers/customer-ops/mcp"
                ) as (read_stream, write_stream, _),
                ClientSession(read_stream, write_stream) as mcp_session,
            ):
                init_res = await mcp_session.initialize()
                assert "billing_lookup" in (init_res.instructions or "")

                # Prompts listing & rendering with arguments
                prompts = (await mcp_session.list_prompts()).prompts
                assert [p.name for p in prompts] == ["escalation_template"]
                rendered_prompt = await mcp_session.get_prompt(
                    "escalation_template",
                    arguments={"issue": "Invoice mismatch", "account_name": "Acme"},
                )
                assert isinstance(rendered_prompt.messages[0].content, TextContent)
                assert (
                    rendered_prompt.messages[0].content.text
                    == "Escalate Invoice mismatch for account Acme"
                )

                # Missing required prompt argument -> MCP error
                with pytest.raises(McpError):
                    await mcp_session.get_prompt(
                        "escalation_template", arguments={"issue": "Only one"}
                    )

                # Tools listing: secret_op is filtered out!
                tools = (await mcp_session.list_tools()).tools
                assert [t.name for t in tools] == [
                    "calc__add",
                    "calc__scale",
                    "billing_lookup",
                ]

                # Direct toolkit tool execution
                scale_res = await mcp_session.call_tool(
                    "calc__scale", arguments={"x": 7}
                )
                assert not scale_res.isError
                assert isinstance(scale_res.content[0], TextContent)
                assert json.loads(scale_res.content[0].text) == {"result": 70}

                # Wrapped agent tool execution with default + selected context parameters
                agent_res = await mcp_session.call_tool(
                    "billing_lookup",
                    arguments={
                        "question": "Refund #42",
                        "region": "eu-west",
                        "internal_note": "do-not-forward",
                    },
                )
                assert not agent_res.isError
                agent_text = " ".join(
                    c.text for c in agent_res.content if isinstance(c, TextContent)
                )
                assert (
                    "Billing[enterprise/eu-west|leaked=no]: Resolve billing issue: Refund #42"
                    in agent_text
                )

            # Live update MCP Server #1: restrict calc toolkit to ONLY `add` and add a second prompt
            patch_tk = await api.patch(
                "/api/v2/mcp-servers/customer-ops/toolkits/calc",
                json={
                    "toolkit": "test_calc",
                    "namespace": "calc",
                    "enabled_tools": ["add"],
                },
            )
            assert patch_tk.status_code == 200
            add_prompt = await api.post(
                "/api/v2/mcp-servers/customer-ops/prompts",
                json={
                    "name": "quick_note",
                    "description": "Simple format prompt",
                    "prompt": "Note: {topic}",
                    "arguments": [{"name": "topic", "required": True}],
                },
            )
            assert add_prompt.status_code == 200

            # Pool was evicted on update -> new MCP session reflects updated tool & prompt surface!
            async with (
                asyncio.timeout(10),
                streamable_http_client(
                    f"{api_base}/api/v2/mcp-servers/customer-ops/mcp"
                ) as (read_stream, write_stream, _),
                ClientSession(read_stream, write_stream) as mcp_session_updated,
            ):
                await mcp_session_updated.initialize()
                updated_tools = [
                    t.name for t in (await mcp_session_updated.list_tools()).tools
                ]
                assert updated_tools == ["calc__add", "billing_lookup"]
                updated_prompts = [
                    p.name for p in (await mcp_session_updated.list_prompts()).prompts
                ]
                assert updated_prompts == ["escalation_template", "quick_note"]

            # Consume MCP Server #2 (`engineering-ops`) independently
            async with (
                asyncio.timeout(10),
                streamable_http_client(
                    f"{api_base}/api/v2/mcp-servers/engineering-ops/mcp"
                ) as (read_stream, write_stream, _),
                ClientSession(read_stream, write_stream) as eng_session,
            ):
                await eng_session.initialize()
                eng_tools = (await eng_session.list_tools()).tools
                assert [t.name for t in eng_tools] == ["diagnose_tech"]
                eng_res = await eng_session.call_tool(
                    "diagnose_tech", arguments={"query": "Timeout on /ask"}
                )
                assert not eng_res.isError
                eng_text = " ".join(
                    c.text for c in eng_res.content if isinstance(c, TextContent)
                )
                assert "Tech[sdk@prod-eu]: Timeout on /ask" in eng_text

            # ---------------------------------------------------------------
            # Part B: Create & Maintain Multiple A2A Servers + Consume via A2A
            # ---------------------------------------------------------------
            a2a_1_resp = await api.post(
                "/api/v2/a2a-servers",
                json={
                    "server_id": "support-router",
                    "name": "Unified Support A2A Server",
                    "description": "Routes billing and technical inquiries.",
                    "skills": [
                        {
                            "id": "billing",
                            "agent_id": "billing_agent",
                            "tags": ["billing", "finance"],
                            "default_arguments": {
                                "customer_tier": "vip",
                                "region": "us-east",
                            },
                            "enabled": True,
                        },
                        {
                            "id": "technical",
                            "agent_id": "tech_agent",
                            "tags": ["engineering", "sdk"],
                            "default_arguments": {"component": "a2a-gateway"},
                            "enabled": True,
                        },
                        {
                            "id": "disabled_skill",
                            "agent_id": "tech_agent",
                            "enabled": False,
                        },
                    ],
                },
            )
            assert a2a_1_resp.status_code == 201, a2a_1_resp.text

            a2a_2_resp = await api.post(
                "/api/v2/a2a-servers",
                json={
                    "server_id": "tech-direct",
                    "name": "Direct Tech A2A Server",
                    "skills": [
                        {
                            "id": "tech",
                            "agent_id": "tech_agent",
                            "default_arguments": {"component": "direct"},
                        }
                    ],
                },
            )
            assert a2a_2_resp.status_code == 201, a2a_2_resp.text

            listed_a2a = (await api.get("/api/v2/a2a-servers")).json()
            assert [s["server_id"] for s in listed_a2a] == [
                "support-router",
                "tech-direct",
            ]

            # Discover AgentCard via standard A2A well-known path using fetch_agent_card
            support_base_url = f"{api_base}/api/v2/a2a-servers/support-router"
            async with httpx.AsyncClient() as raw_http:
                card = await fetch_agent_card(
                    support_base_url,
                    use_tls=False,
                    http_client=raw_http,
                    allow_private_network_endpoints=True,
                )
            assert card.name == "Unified Support A2A Server"
            # Disabled skill is NOT advertised; billing & technical inherit agent title/description!
            assert [s.id for s in card.skills] == ["billing", "technical"]
            assert card.skills[0].name == "Billing Specialist"

            # Stream a message to `billing` skill via real A2A client
            a2a_http_client = httpx.AsyncClient()
            a2a_client = await build_a2a_client(
                support_base_url,
                use_tls=False,
                http_client=a2a_http_client,
                allow_private_network_endpoints=True,
            )
            try:
                acc_billing = ResponseTextAccumulator()
                async for event in a2a_client.send_message(
                    build_send_request(
                        "Check invoice #900",
                        metadata={"skill_id": "billing"},
                    )
                ):
                    acc_billing.add(event)
                assert any(
                    "Billing[vip/us-east|leaked=no]: Check invoice #900" in t
                    for t in acc_billing.texts()
                )

                # Stream a message to `technical` skill on the SAME A2A Server, overriding argument
                acc_tech = ResponseTextAccumulator()
                async for event in a2a_client.send_message(
                    build_send_request(
                        "Fix gRPC stream",
                        metadata={
                            "skill_id": "technical",
                            "arguments": {"component": "router"},
                        },
                    )
                ):
                    acc_tech.add(event)
                assert any(
                    "Tech[router@unset]: Fix gRPC stream" in t for t in acc_tech.texts()
                )

                # Omitting skill_id when multiple skills exist and default_skill_id is unset ->TASK_STATE_FAILED
                failed_states: list[int] = []
                async for event in a2a_client.send_message(
                    build_send_request("Ambiguous request")
                ):
                    if event.WhichOneof("payload") == "status_update":
                        failed_states.append(event.status_update.status.state)
                    elif event.WhichOneof("payload") == "task":
                        failed_states.append(event.task.status.state)
                assert a2a_pb2.TaskState.TASK_STATE_FAILED in failed_states

                # Configure default_skill_id="billing" via PATCH and verify omitted skill_id now routes to billing!
                patch_a2a = await api.patch(
                    "/api/v2/a2a-servers/support-router",
                    json={"default_skill_id": "billing"},
                )
                assert patch_a2a.status_code == 200

                acc_default = ResponseTextAccumulator()
                async for event in a2a_client.send_message(
                    build_send_request("Default skill invoice question")
                ):
                    acc_default.add(event)
                assert any(
                    "Billing[vip/us-east|leaked=no]: Default skill invoice question"
                    in t
                    for t in acc_default.texts()
                )
            finally:
                await a2a_client.close()
                await a2a_http_client.aclose()

            # Consume A2A Server #2 (`tech-direct`): single enabled skill auto-routes without skill_id!
            direct_base_url = f"{api_base}/api/v2/a2a-servers/tech-direct"
            direct_http = httpx.AsyncClient()
            direct_client = await build_a2a_client(
                direct_base_url,
                use_tls=False,
                http_client=direct_http,
                allow_private_network_endpoints=True,
            )
            try:
                acc_direct = ResponseTextAccumulator()
                async for event in direct_client.send_message(
                    build_send_request("Ping direct server")
                ):
                    acc_direct.add(event)
                assert any(
                    "Tech[direct@unset]: Ping direct server" in t
                    for t in acc_direct.texts()
                )
            finally:
                await direct_client.close()
                await direct_http.aclose()

            # Delete servers and verify 404 on consumption
            del_mcp = await api.delete("/api/v2/mcp-servers/engineering-ops")
            assert del_mcp.status_code == 200
            assert (
                await api.post("/api/v2/mcp-servers/engineering-ops/mcp")
            ).status_code == 404

            del_a2a = await api.delete("/api/v2/a2a-servers/tech-direct")
            assert del_a2a.status_code == 200
            assert (
                await api.get(
                    "/api/v2/a2a-servers/tech-direct/.well-known/agent-card.json"
                )
            ).status_code == 404
    finally:
        await server.shutdown()
