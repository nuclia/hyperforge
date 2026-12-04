"""Tests for consuming an external HTTP/JSON-RPC A2A server."""

from types import SimpleNamespace

import httpx
import hyperforge_a2a.driver as driver_module
from a2a.helpers import (
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    TaskState,
)
from hyperforge_a2a.client import build_a2a_client, fetch_agent_card
from hyperforge_a2a.config_driver import A2AInnerConfig
from hyperforge_a2a.driver import A2ADriver
from hyperforge_a2a.toolkit import A2AToolkit, A2AToolkitConfig
from sse_starlette.sse import AppStatus
from starlette.applications import Starlette

from hyperforge.harness_sdk import ToolCallContext, ToolkitRuntime
from hyperforge.memory.memory import NoMemorySessionMemory
from hyperforge.models import Context, MemoryConfig
from hyperforge.server.cache import NoCache


class _JsonRpcEchoExecutor(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(
            state=TaskState.TASK_STATE_WORKING,
            message=new_text_message("Working"),
        )
        await updater.add_artifact(
            [new_text_part(f"External answer: {get_message_text(context.message)}")]
        )
        await updater.update_status(
            state=TaskState.TASK_STATE_COMPLETED,
            message=new_text_message("Complete"),
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        await TaskUpdater(event_queue, task.id, task.context_id).cancel()


def _jsonrpc_a2a_app() -> Starlette:
    card = AgentCard(
        name="Test HTTP A2A Agent",
        description="In-process JSON-RPC A2A test server.",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url="http://a2a.test")
        ],
        skills=[
            AgentSkill(
                id="echo",
                name="Echo",
                description="Returns the submitted question.",
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            )
        ],
    )
    handler = DefaultRequestHandler(_JsonRpcEchoExecutor(), InMemoryTaskStore(), card)
    return Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, "/"),
        ]
    )


async def test_http_agent_card_discovery_streams_into_context(monkeypatch):
    # sse-starlette caches this event process-wide, but pytest gives async tests
    # separate event loops. Do not reuse a closed loop's event.
    AppStatus.should_exit_event = None

    async def build_test_client(*_args, **_kwargs):
        http_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_jsonrpc_a2a_app()),
            base_url="http://a2a.test",
        )
        return await build_a2a_client(
            "http://a2a.test",
            use_tls=False,
            http_client=http_client,
            allow_private_network_endpoints=True,
        )

    async def fetch_test_card(*_args, **_kwargs):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_jsonrpc_a2a_app()),
            base_url="http://a2a.test",
        ) as http_client:
            return await fetch_agent_card(
                "http://a2a.test",
                use_tls=False,
                http_client=http_client,
                allow_private_network_endpoints=True,
            )

    monkeypatch.setattr(driver_module, "build_a2a_client", build_test_client)
    monkeypatch.setattr(driver_module, "fetch_agent_card", fetch_test_card)

    drivers = {
        "remote-a2a": A2ADriver(
            name="Remote A2A",
            provider="a2a",
            config=A2AInnerConfig(endpoint="http://a2a.test"),
        )
    }
    tk = await A2AToolkit.from_config(
        A2AToolkitConfig(id="http-a2a", source="remote-a2a"),
        runtime=ToolkitRuntime(drivers=drivers),
    )
    discovered_tools = await tk.get_tools()
    assert [t.name for t in discovered_tools] == ["echo"]
    a2a_tool = discovered_tools[0]
    session = NoMemorySessionMemory(
        MemoryConfig(), "client-agent", "default", cache=NoCache()
    )
    session.init("http-a2a-session")
    memory = session.start_question("Is HTTP A2A supported?")
    fake_harness = SimpleNamespace(
        model_client=None,
        execution_context={"drivers": drivers, "memory": memory},
    )

    try:
        output = await a2a_tool.execute(
            ToolCallContext(
                harness=fake_harness,  # type: ignore[arg-type]
                name="echo",
                id="call-1",
            ),
            {"question": "Is HTTP A2A supported?"},
        )
    finally:
        AppStatus.should_exit_event = None

    context = Context.model_validate(
        {
            "original_question_uuid": None,
            "actual_question_uuid": None,
            **output.contexts[0],
        }
    )
    assert context.title == "Test HTTP A2A Agent: Echo"
    assert context.summary == "External answer: Is HTTP A2A supported?"
    assert [chunk.text for chunk in context.chunks] == [context.summary]
