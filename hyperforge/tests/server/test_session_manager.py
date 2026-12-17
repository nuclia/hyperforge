from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hyperforge.interaction import AnswerOperation
from hyperforge.models import MemoryConfig
from hyperforge.pubsub import StartInteraction
from hyperforge.server.session import SessionManager


@pytest.mark.asyncio
async def test_ephemeral_session_uses_no_persistent_harness_storage():
    manager = SessionManager(
        settings=SimpleNamespace(
            answers_subject="arag.{account}.{agent_id}.{config_id}.{session}.{question}.answer",
            internal_nucliadb_url="",
            internal_nua_api="",
            internal_nua=False,
            local_openai=None,
            external_nua_api_key=None,
            standalone=False,
            allow_private_network_endpoints=False,
        ),
        broker=None,  # type: ignore[arg-type]
        agent_manager=SimpleNamespace(get_agent_config=AsyncMock()),
        cache=None,
    )
    manager.agent_manager.get_agent_config.return_value = SimpleNamespace(
        memory=MemoryConfig(),
        rules=SimpleNamespace(rules=[]),
    )

    task = MagicMock()
    message = StartInteraction(
        account="account",
        agent_id="agent",
        session="ephemeral",
        question_id="question-id",
        question="question",
    )

    with (
        patch(
            "hyperforge.server.session.get_state",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(),
        ) as mocked_get_state,
        patch.object(manager, "answer", new=MagicMock(return_value=object())),
        patch("hyperforge.server.session.asyncio.create_task", return_value=task),
    ):
        await manager.activate(message)

    mocked_get_state.assert_awaited_once()
    assert mocked_get_state.await_args.kwargs["storage"] is None
    assert mocked_get_state.await_args.kwargs["harness_memory"] is None


@pytest.mark.asyncio
async def test_activate_reports_sanitized_failure():
    manager = SessionManager(
        settings=SimpleNamespace(
            answers_subject="arag.{account}.{agent_id}.{config_id}.{session}.{question}.answer",
            internal_nucliadb_url="",
        ),
        broker=None,  # type: ignore[arg-type]
        agent_manager=SimpleNamespace(
            get_agent_config=AsyncMock(
                side_effect=RuntimeError("password=hunter2 invalid configuration")
            )
        ),
        cache=None,
    )
    manager.callback = AsyncMock()
    manager.send_message = AsyncMock()
    message = StartInteraction(
        account="account",
        agent_id="agent",
        session="session",
        question_id="question-id",
        question="question",
    )

    await manager.activate(message)

    manager.callback.assert_awaited_once()
    answer = manager.callback.await_args.args[1]
    assert answer.operation == AnswerOperation.ERROR
    assert answer.exception is not None
    assert "hunter2" not in answer.exception.detail
