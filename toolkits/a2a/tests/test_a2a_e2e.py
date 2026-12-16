"""End-to-end test of AgentHarness + A2AToolkit dynamic AgentCard discovery using NUA."""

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


class _LocalEngineeringOpsA2AExecutor(AgentExecutor):
    """Multi-capability local A2A agent dispatching strictly by discovered ``skill_id``."""

    def __init__(self) -> None:
        self.invocations: list[tuple[str, str]] = []

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        question = get_message_text(context.message)
        skill_id = str(context.metadata.get("skill_id") or "")
        self.invocations.append((skill_id, question))

        task = context.current_task or new_task_from_user_message(context.message)
        if context.current_task is None:
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.update_status(
            state=TaskState.TASK_STATE_WORKING,
            message=new_text_message(f"Executing skill {skill_id or 'unknown'}..."),
        )

        if skill_id == "incident_postmortems":
            answer_text = (
                "Incident INC-2026-0419 postmortem: Atlas database connection pool "
                "exhaustion resolved by increasing max_connections to 500."
            )
        elif skill_id == "release_registry":
            answer_text = (
                "Project Zephyr release record: release code is ZEPHYR-8421-DELTA, "
                "deployment region is eu-west-3, and release lead is Elena Vance."
            )
        elif skill_id == "vendor_contracts":
            answer_text = (
                "Vendor contract VND-9910: CloudMetrics annual renewal on 2027-03-01, "
                "cap $140,000, procurement owner Marcus Chen."
            )
        else:
            await updater.update_status(
                state=TaskState.TASK_STATE_FAILED,
                message=new_text_message(f"Unknown or missing skill_id: {skill_id!r}"),
            )
            return

        await updater.add_artifact([new_text_part(answer_text)], name="answer")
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
        name="Engineering Operations A2A Hub",
        description=(
            "Central engineering operations hub providing incident postmortems, "
            "software release registry records, and vendor procurement contracts."
        ),
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=True, extended_agent_card=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        supported_interfaces=[
            AgentInterface(protocol_binding="GRPC", url=f"127.0.0.1:{port}")
        ],
        skills=[
            AgentSkill(
                id="incident_postmortems",
                name="Incident Postmortem Archive",
                description=(
                    "Search historical production outage timelines, root-cause analyses, "
                    "and SEV-1 remediation tickets."
                ),
                tags=["incidents", "sre", "postmortem"],
                examples=["What caused incident INC-2026-0419?"],
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            ),
            AgentSkill(
                id="release_registry",
                name="Release Registry Lookup",
                description=(
                    "Look up active software project release codes, target deployment "
                    "regions, and assigned release leads."
                ),
                tags=["releases", "deployments", "engineering"],
                examples=["What is the release code and lead for Project Zephyr?"],
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            ),
            AgentSkill(
                id="vendor_contracts",
                name="Vendor Contracts & Procurement",
                description=(
                    "Retrieve third-party SaaS contract renewal dates, annual spend caps, "
                    "and procurement owners."
                ),
                tags=["procurement", "vendors", "finance"],
                examples=["When does the CloudMetrics vendor contract renew?"],
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            ),
        ],
    )
    handler = DefaultRequestHandler(
        executor,
        InMemoryTaskStore(),
        card,
        extended_agent_card=card,
    )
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
    executor = _LocalEngineeringOpsA2AExecutor()
    server = await _start_local_a2a_server(executor, port)
    state = None

    try:
        config = HarnessAgentConfig(
            execution_mode="loop",
            model=llm_defaults.smart,
            system_prompt=(
                "You are an engineering operations assistant. Use the available tools "
                "when needed to answer the user's question accurately and concisely."
            ),
            drivers=[
                A2ADriverConfig(
                    identifier="local-eng-ops-a2a",
                    name="Local Engineering Ops A2A",
                    provider="a2a",
                    config=A2AInnerConfig(endpoint=f"127.0.0.1:{port}"),
                )
            ],
            toolkits=[
                A2AToolkitConfig(
                    source="local-eng-ops-a2a",
                    namespace="eng_ops",
                    title="Engineering Operations A2A Hub",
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

    assert len(executor.invocations) >= 1
    invoked_skills = [skill_id for skill_id, _ in executor.invocations]
    assert "release_registry" in invoked_skills
    assert any(
        skill_id == "release_registry" and "zephyr" in q.lower()
        for skill_id, q in executor.invocations
    )
    assert len(question_memory.contexts) >= 1
    assert any("ZEPHYR-8421-DELTA" in ctx.summary for ctx in question_memory.contexts)
    assert question_memory.final_answer is not None
    answer_lower = question_memory.final_answer.lower()
    assert "zephyr-8421-delta" in answer_lower
    assert "eu-west-3" in answer_lower
    assert "elena vance" in answer_lower
