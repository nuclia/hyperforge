"""Unit tests for unified HarnessStorage session history and client-managed chat_history overrides."""

import pytest

from hyperforge.harness import HarnessAgent, HarnessAgentConfig, TurnRequest
from hyperforge.harness_sdk import InMemoryHarnessStorage
from hyperforge.llm import NoopNuaClient
from hyperforge.manager import Manager
from hyperforge.models import HistoryQuestionAnswer


async def _make_history_echo_agent(
    storage: InMemoryHarnessStorage,
) -> tuple[HarnessAgent, Manager]:
    cfg = HarnessAgentConfig(
        execution_mode="code",
        code=(
            "hist = agent_context['history']\n"
            "summary = '|'.join(m['role'] + ':' + m['content'] for m in hist)\n"
            "output({'answer': summary or 'EMPTY', 'is_answered': True})"
        ),
    )
    agent = await HarnessAgent.from_config_class(cfg, storage=storage)
    manager = Manager()
    manager.nua = NoopNuaClient()
    return agent, manager


@pytest.mark.asyncio
async def test_client_history_overrides_session_history():
    """Client-provided chat_history takes precedence over persisted HarnessStorage history;
    omitting chat_history falls back to persisted HarnessStorage history."""
    storage = InMemoryHarnessStorage()
    agent, manager = await _make_history_echo_agent(storage)

    # 1. Persist one server-side turn
    first_res = await agent(
        TurnRequest(question="Server Q", session_id="session-1", agent_id="agent-1"),
        manager,
    )
    assert first_res.final_answer == "EMPTY"

    # 2. Explicit client_history overrides persisted history
    client_history = [HistoryQuestionAnswer(question="Client Q", answer="Client A")]
    second_res = await agent(
        TurnRequest(
            question="New question",
            session_id="session-1",
            agent_id="agent-1",
            chat_history=client_history,
        ),
        manager,
    )
    assert second_res.final_answer == "user:Client Q|assistant:Client A"
    assert "Server Q" not in (second_res.final_answer or "")

    # 3. Omitting chat_history falls back to persisted HarnessStorage turns
    third_res = await agent(
        TurnRequest(
            question="Follow-up",
            session_id="session-1",
            agent_id="agent-1",
        ),
        manager,
    )
    assert "user:Server Q" in (third_res.final_answer or "")


@pytest.mark.asyncio
async def test_empty_list_chat_history_overrides_server_history():
    """An explicit chat_history=[] clears history for that turn instead of falling back to persisted turns."""
    storage = InMemoryHarnessStorage()
    agent, manager = await _make_history_echo_agent(storage)

    await agent(
        TurnRequest(question="Server Q", session_id="session-2", agent_id="agent-1"),
        manager,
    )

    # Omitting chat_history -> sees persisted turn
    omitted_res = await agent(
        TurnRequest(question="Q2", session_id="session-2", agent_id="agent-1"),
        manager,
    )
    assert "user:Server Q" in (omitted_res.final_answer or "")

    # Passing chat_history=[] -> sees zero prior messages
    empty_res = await agent(
        TurnRequest(
            question="Q3",
            session_id="session-2",
            agent_id="agent-1",
            chat_history=[],
        ),
        manager,
    )
    assert empty_res.final_answer == "EMPTY"
