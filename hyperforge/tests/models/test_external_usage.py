from unittest.mock import MagicMock

import pytest

from hyperforge.harness import HarnessEventBridge, InteractionChannel, TurnRequest
from hyperforge.harness_sdk import HarnessEvent, HarnessEventType
from hyperforge.interaction import AragAnswer
from hyperforge.models import ExternalUsage, ExternalUsageOperation


def test_external_usage_defaults_and_roundtrip():
    usage = ExternalUsage(
        operation=ExternalUsageOperation.INTERNET_SEARCH,
        provider="perplexity",
        model="search",
    )

    assert usage.operation == ExternalUsageOperation.INTERNET_SEARCH
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.requests == 1
    assert usage.provider == "perplexity"
    assert usage.model == "search"
    assert ExternalUsage.model_validate(usage.model_dump()) == usage


@pytest.mark.asyncio
async def test_bridge_workflow_step_forwards_external_usage():
    answers: list[AragAnswer] = []

    async def callback(answer: AragAnswer):
        answers.append(answer)

    fake_harness = MagicMock(agent_id="root", conversation_id="session", model="test")
    turn = TurnRequest(question="Question", session_id="session", agent_id="agent")
    bridge = HarnessEventBridge(
        fake_harness, turn, InteractionChannel(emit_answer=callback)
    )
    usage = ExternalUsage(
        operation=ExternalUsageOperation.INTERNET_SEARCH,
        provider="perplexity",
        model="sonar-pro",
        input_tokens=12,
        output_tokens=7,
    )

    await bridge.handle_event(
        HarnessEvent(
            id="ev-1",
            type=HarnessEventType.WORKFLOW_STEP,
            conversation_id="session",
            agent_id="root",
            payload={
                "module": "perplexity",
                "title": "Search results",
                "agent_path": "/context/perplexity",
                "timeit": 0.1,
                "external_usage": [usage.model_dump(mode="json")],
            },
        )
    )

    assert bridge.result.steps[0].external_usage == [usage]
    assert answers[0].step is not None
    assert answers[0].step.external_usage == [usage]
