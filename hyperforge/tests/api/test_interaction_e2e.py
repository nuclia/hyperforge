from typing import Any, Dict, List

import pytest
from httpx import AsyncClient
from nucliadb_models.resource import KnowledgeBoxObj

from hyperforge.api.models import InteractionRequest
from hyperforge.interaction import AragAnswer
from hyperforge.server.session import SessionManager

pytestmark = [
    pytest.mark.vcr(
        ignore_localhost=True,
        ignore_hosts=[
            "generativelanguage.googleapis.com",
            "vertexaisearch.cloud.google.com",
            "test",
        ],
    ),
    pytest.mark.asyncio,
]

OWNER_HEADERS = {
    "X-STF-USER": "user1",
    "X-STF-ACCOUNT": "nuclia",
    "X-STF-ACCOUNT-TYPE": "basic",
    "X-STF-ROLES": "SOWNER",
}

CONFIG = {
    "rules": {"rules": ["Be direct and clear", {"prompt": "Talk like a lawyer"}]},
    "toolkits": [
        {
            "toolkit": "static",
            "namespace": "static",
            "title": "Google agent",
            "context": "Nuclia is the best system in the world. It has ISO 27001 and SOC 2 certifications.",
        },
        {"toolkit": "context_ops", "namespace": "context_ops"},
        {"toolkit": "synthesis", "namespace": "summarize", "title": "Summarize agent"},
        {"toolkit": "evaluation", "namespace": "remi", "title": "Validation agent"},
    ],
    "harness": {
        "execution_mode": "code",
        "harness_config": {},
        "code": (
            "wf_res = static__get_static_context()\n"
            "wf_val = context_ops__validate_contexts(question=question, contexts=wf_res.get('contexts', []), prune=True)\n"
            "contexts = wf_val['contexts']\n"
            "wf_gen = summarize__synthesize_answer(question=question, contexts=contexts)\n"
            "remi__evaluate_remi(question=question, answer=wf_gen['answer'], contexts=contexts)\n"
            "output({'answer': wf_gen['answer'], 'citations': wf_gen['citations'], 'contexts': contexts, "
            "'is_answered': wf_gen['is_answered']})\n"
        ),
    },
}


async def config_arag(
    arag_api: AsyncClient, arag_kb: KnowledgeBoxObj, config: Dict[str, Any]
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/rules",
        json=config.get("rules"),
        headers=OWNER_HEADERS,
    )
    assert resp.status_code == 200

    for driver in config.get("drivers", []):
        resp = await arag_api.post(
            f"/api/v2/agent/{arag_kb.uuid}/drivers",
            json=driver,
            headers=OWNER_HEADERS,
        )
        assert resp.status_code == 200

    for tk in config.get("toolkits", []):
        resp = await arag_api.post(
            f"/api/v2/agent/{arag_kb.uuid}/configurations/default/toolkits",
            json=tk,
            headers=OWNER_HEADERS,
        )
        assert resp.status_code == 200

    if "harness" in config:
        resp = await arag_api.patch(
            f"/api/v2/agent/{arag_kb.uuid}/configurations/default/harness",
            json=config["harness"],
            headers=OWNER_HEADERS,
        )
        assert resp.status_code == 200


async def test_arag_interaction_e2e(
    arag_kb: KnowledgeBoxObj,
    arag_api: AsyncClient,
    arag_api_session: str,
    arag_server: SessionManager,
):
    await config_arag(arag_api, arag_kb, CONFIG)

    result: List[AragAnswer] = []
    async with arag_api.stream(
        "POST",
        f"/api/v2/agent/{arag_kb.uuid}/session/{arag_api_session}",
        json=InteractionRequest(
            question="What certifications does Nuclia have?",
        ).model_dump(),
        timeout=200,
        headers={
            "X-STF-USER": "user1",
            "X-STF-ACCOUNT": "nuclia",
            "X-STF-ACCOUNT-TYPE": "basic",
            "X-STF-ROLES": "SESSIONMEMBER",
        },
    ) as response:
        async for json_body in response.aiter_lines():
            result.append(AragAnswer.model_validate_json(json_body))

    assert len(result) > 2
    assert result[-2].answer
    assert "27001" in result[-2].answer
