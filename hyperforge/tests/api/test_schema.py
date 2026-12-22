from httpx import AsyncClient
from nucliadb_models.resource import KnowledgeBoxObj

HEADERS = {
    "X-STF-USER": "user1",
    "X-STF-ACCOUNT": "nuclia",
    "X-STF-ACCOUNT-TYPE": "basic",
    "X-STF-ROLES": "SOWNER",
}


async def test_arag_schema(arag_kb: KnowledgeBoxObj, arag_api: AsyncClient):
    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/schema",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"drivers", "toolkits", "skills"}
    assert "agents" not in body


async def test_arag_v2_schema_drivers_and_toolkits(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/schema",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    body = resp.json()
    drivers = body.get("drivers", {})
    toolkits = body.get("toolkits", {})
    for key in ["nucliadb", "sync"]:
        assert key in drivers
    assert "static" in toolkits
