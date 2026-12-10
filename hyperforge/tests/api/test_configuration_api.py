from httpx import AsyncClient
from nucliadb_models.resource import KnowledgeBoxObj

HEADERS = {
    "X-STF-USER": "user1",
    "X-STF-ACCOUNT": "nuclia",
    "X-STF-ACCOUNT-TYPE": "basic",
    "X-STF-ROLES": "SOWNER",
}
DEFAULT_MCP_PARAMETERS = {
    "query": {"type": "string", "description": "User question"},
}
CUSTOM_MCP_PARAMETERS = {"user_id": {"type": "string"}}


async def test_arag_configuration_rules(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/rules",
        json={"rules": ["rule1", "rule2", {"prompt": "rule3"}]},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/rules",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert {"rules": ["rule1", "rule2", {"prompt": "rule3"}]} == resp.json()


async def test_arag_configuration_toolkits_and_harness_crud(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Initial docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    tk_id = resp.json()["id"]

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Initial docs"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits/{tk_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "Updated docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Updated docs"

    resp = await arag_api.put(
        f"/api/v2/agent/{arag_kb.uuid}/config",
        json={
            "execution_mode": "code",
            "code": "res = docs__get_static_context()\noutput(res)\n",
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits/{tk_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert len(resp.json()) == 0


async def test_arag_configuration_toolkit_uuid_validation(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    bad_id = "not-uuid"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits/{bad_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "hola2"},
        headers=HEADERS,
    )
    assert resp.status_code == 422

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/toolkits/{bad_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 422
