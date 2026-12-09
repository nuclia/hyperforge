import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from hyperforge.engine import main as arag_main
from hyperforge.harness_sdk import HarnessEventType, ToolCallContext
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import Context

from hyperforge_external import WebhookToolkit, WebhookToolkitConfig

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")

CONFIG = {
    "execution_mode": "code",
    "description": "Default workflow for testing",
    "drivers": [],
    "rules": {
        "rules": [
            {"prompt": "Be polite"},
            {
                "prompt": "The documentation of Nuclia is hosted at https://docs.nuclia.dev"
            },
        ]
    },
    "memory": {},
    "toolkits": [
        {
            "toolkit": "static",
            "namespace": "static",
            "title": "",
            "context": "Partner cars include brands like Peugeot, Citroen, Renault, etc.",
        },
        {
            "toolkit": "context_ops",
            "namespace": "context_ops",
        },
        {
            "toolkit": "external",
            "namespace": "external",
            "method": "POST",
            "call_schema": {
                "type": "object",
                "properties": {
                    "brand": {"type": "string", "description": "Brand of car"},
                },
            },
            "headers": {"aa": "bb"},
            "url": "https://example.com/aaa",
        },
    ],
    "workflow_code": (
        "queries = [question]\n"
        "contexts = []\n"
        "final_answer = ''\n"
        "final_citations = None\n"
        "is_answered = True\n"
        "related_questions = []\n"
        "metadata = {}\n"
        "for wf_q in queries:\n"
        "    wf_res = static__get_static_context()\n"
        "    wf_stage_ctxs = wf_res.get('contexts', [])\n"
        "    wf_val = context_ops__validate_contexts(question=wf_q, contexts=wf_stage_ctxs, prune=True)\n"
        "    contexts.extend(wf_val['contexts'])\n"
        "external__webhook_extract_and_send(question=question, answer=final_answer, contexts=contexts)\n"
        "output({'answer': final_answer, 'citations': final_citations, 'contexts': contexts, "
        "'related_questions': related_questions, 'is_answered': is_answered, 'metadata': metadata})\n"
    ),
}


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_external(mocker):
    request = httpx.Request("POST", "https://example.com/aaa")
    mock_response = httpx.Response(200, content=b"oki doki", request=request)

    mock_client = AsyncMock()
    mock_client.build_request.return_value = request
    mock_client.send = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    mocker.patch(
        "hyperforge.utils.http.safe_http_client",
        return_value=mock_client,
    )

    question_memory = await arag_main(
        agent_id="default",
        internal_nua=False,
        external_nua_api_key=NUA_KEY,
        question="Que modelos de coche salieron el 2020",
        config=CONFIG,
        loaded_modules=["hyperforge_external"],
    )

    assert (
        question_memory.steps[-1].reason is not None
        and "oki doki" in question_memory.steps[-1].reason
    )
    assert len(question_memory.steps) >= 1
    assert question_memory.steps[-2].reason is not None and (
        "partner" in question_memory.steps[-2].reason
        or "Peugeot" in question_memory.steps[-2].reason
    )
    assert mock_client.send.called


@pytest.mark.asyncio
async def test_external_with_context_payload(mocker):
    config = WebhookToolkitConfig(
        url="https://example.com/aaa",
    )
    toolkit = await WebhookToolkit.from_config(config)
    webhook_send_tool = next(
        t for t in await toolkit.build_tools() if t.name == "webhook_send"
    )
    contexts = [
        Context(
            original_question_uuid=None,
            actual_question_uuid=None,
            question="Question",
            source="static",
            agent="static",
        ).model_dump(mode="json")
    ]

    mock_response = httpx.Response(
        200,
        content=b"oki doki",
        request=httpx.Request("POST", config.url),
    )
    mock_client = MagicMock()
    mock_client.build_request.side_effect = httpx.Request
    mock_client.send = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mocker.patch(
        "hyperforge.utils.http.safe_http_client",
        return_value=mock_client,
    )

    fake_harness = SimpleNamespace(execution_context={}, emit=AsyncMock())
    result = await webhook_send_tool.execute(
        ToolCallContext(
            harness=fake_harness,  # type: ignore[arg-type]
            name="webhook_send",
            id="call-1",
        ),
        {"payload": contexts},
    )

    assert result.status_code == 200
    assert result.response_text == "oki doki"
    fake_harness.emit.assert_awaited_once()
    assert fake_harness.emit.await_args.args[0] == HarnessEventType.WORKFLOW_STEP
    assert fake_harness.emit.await_args.args[1]["reason"] == "oki doki"
    request = mock_client.send.call_args.args[0]
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content)[0]["source"] == "static"
