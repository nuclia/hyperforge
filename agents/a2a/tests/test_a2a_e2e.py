"""End-to-end test of AgentHarness + A2AToolkit against a local A2A gRPC server using NUA."""

from __future__ import annotations

import os
import socket
from concurrent import futures

import grpc
import pytest
from a2a.helpers import (
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler, GrpcHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    TaskState,
    a2a_pb2_grpc,
)
from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig
from hyperforge.llm_config import llm_defaults
from hyperforge.memory.memory import NoMemorySessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig
from hyperforge.server.cache import NoCache

from hyperforge_a2a import A2AToolkitConfig
from hyperforge_a2a.config_driver import A2ADriverConfig, A2AInnerConfig

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LocalReleaseA2AExecutor(AgentExecutor):
    """Local example A2A agent serving deterministic release registry facts."""

    def __init__(self) -> None:
        self.received_questions: list[str] = []

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        question = get_message_text(context.message)
        self.received_questions.append(question)
        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(
            state=TaskState.TASK_STATE_WORKING,
            message=new_text_message("Looking up release registry..."),
        )
        await updater.add_artifact(
            [
                new_text_part(
                    "Project Zephyr release record: release code is ZEPHYR-8421-DELTA, "
                    "deployment region is eu-west-3, and release lead is Elena Vance."
                )
            ],
            name="answer",
        )
        await updater.update_status(
            state=TaskState.TASK_STATE_COMPLETED,
            message=new_text_message("Completed"),
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        await TaskUpdater(event_queue, task.id, task.context_id).cancel()


async def _start_local_a2a_server(
    executor: AgentExecutor, port: int
) -> grpc.aio.Server:
    card = AgentCard(
        name="Local Release Registry A2A Agent",
        description="Provides internal Project Zephyr release codes, regions, and leads.",
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        supported_interfaces=[
            AgentInterface(protocol_binding="GRPC", url=f"127.0.0.1:{port}")
        ],
        skills=[
            AgentSkill(
                id="release_lookup",
                name="Release Registry Lookup",
                description="Look up internal release codes, deployment regions, and leads.",
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            )
        ],
    )
    handler = DefaultRequestHandler(executor, InMemoryTaskStore(), card)
    server = grpc.aio.server(futures.ThreadPoolExecutor(max_workers=4))
    a2a_pb2_grpc.add_A2AServiceServicer_to_server(GrpcHandler(handler), server)
    server.add_insecure_port(f"127.0.0.1:{port}")
    await server.start()
    return server


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_harness_a2a_toolkit_e2e_with_local_a2a_server():
    load_entry_point_plugins()
    port = _free_port()
    executor = _LocalReleaseA2AExecutor()
    server = await _start_local_a2a_server(executor, port)
    state = None

    try:
        config = HarnessAgentConfig(
            execution_mode="loop",
            model=llm_defaults.smart,
            system_prompt=(
                "You are a release assistant. Always query the `release_registry__a2a_send` "
                "tool to retrieve internal project release details before answering."
            ),
            drivers=[
                A2ADriverConfig(
                    identifier="local-release-a2a",
                    name="Local Release A2A",
                    provider="a2a",
                    config=A2AInnerConfig(endpoint=f"127.0.0.1:{port}"),
                )
            ],
            toolkits=[
                A2AToolkitConfig(
                    source="local-release-a2a",
                    namespace="release_registry",
                    title="Release Registry A2A Agent",
                )
            ],
        )

        state = await get_state(
            agent_id="a2a-e2e-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )

        session = NoMemorySessionMemory(
            MemoryConfig(), "a2a-e2e-agent", "default", cache=NoCache()
        )
        session.init("a2a-e2e-session")
        question_memory = session.start_question(
            "What are the release code, deployment region, and release lead for Project Zephyr?"
        )

        await state.agent(question_memory, state.manager)
    finally:
        if state is not None:
            await state.manager.aclose()
        await server.stop(grace=1)

    assert len(executor.received_questions) >= 1
    assert any("zephyr" in q.lower() for q in executor.received_questions)
    assert len(question_memory.contexts) == 1
    assert "ZEPHYR-8421-DELTA" in question_memory.contexts[0].summary
    assert question_memory.final_answer is not None
    answer_lower = question_memory.final_answer.lower()
    assert "zephyr-8421-delta" in answer_lower
    assert "eu-west-3" in answer_lower
    assert "elena vance" in answer_lower
