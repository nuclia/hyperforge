import datetime

import pytest
from httpx import AsyncClient
from nucliadb_models.resource import KnowledgeBoxObj

from hyperforge.db.agents import (
    WORKFLOW_PURGE_RETENTION,
    agent_workflow_toolkits,
    harness_workflows,
)
from hyperforge.db.workflow_cleanup import cleanup_deleted_workflows

pytestmark = [
    pytest.mark.vcr(ignore_localhost=True, ignore_hosts=["test"]),
    pytest.mark.asyncio,
]

WORKFLOW_ID = "default"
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


async def create_workflow(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, workflow_id: str
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/workflows",
        json={
            "id": workflow_id,
            "name": workflow_id,
            "description": "Workflow created for tests",
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200


@pytest.mark.parametrize(
    ("extra", "expected_parameters"),
    [
        ({}, DEFAULT_MCP_PARAMETERS),
        ({"parameters": None}, DEFAULT_MCP_PARAMETERS),
        ({"parameters": {}}, DEFAULT_MCP_PARAMETERS),
        ({"parameters": CUSTOM_MCP_PARAMETERS}, CUSTOM_MCP_PARAMETERS),
    ],
    ids=["omitted", "null", "empty", "custom"],
)
async def test_arag_workflow_create_mcp_parameters(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, extra, expected_parameters
):
    url = f"/api/v2/agent/{arag_kb.uuid}/workflows"
    workflow_id = "mcp-parameters"
    resp = await arag_api.post(
        url, json={"id": workflow_id, "name": workflow_id, **extra}, headers=HEADERS
    )
    assert resp.status_code == 200

    resp = await arag_api.get(url, headers=HEADERS)
    assert resp.status_code == 200
    workflow = next(item for item in resp.json() if item["id"] == workflow_id)
    assert workflow["parameters"] == expected_parameters
    assert workflow["required"] == []

    default_workflow = next(item for item in resp.json() if item["id"] == WORKFLOW_ID)
    assert default_workflow["parameters"] == DEFAULT_MCP_PARAMETERS
    assert default_workflow["required"] == []


async def test_arag_workflow_delete(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    workflow_id = "delete-test-workflow"

    await create_workflow(arag_kb, arag_api, workflow_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflows",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert workflow_id not in {workflow["id"] for workflow in resp.json()}

    row = await arag_api_app.agent_manager.database.fetch_one(
        harness_workflows.select()
        .where(harness_workflows.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_workflows.c.agent_id == arag_kb.uuid)
        .where(harness_workflows.c.workflow_id == workflow_id)
    )
    assert row is not None
    assert row["is_deleted"] is True
    assert row["deleted_by"] == HEADERS["X-STF-USER"]
    assert row["deleted_at"] is not None


async def test_arag_workflow_deleted_is_not_actionable(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    workflow_id = "deleted-action-test-workflow"
    await create_workflow(arag_kb, arag_api, workflow_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}",
        json={
            "name": "Updated deleted workflow",
            "description": "Should not update",
            "parameters": {},
            "required": [],
        },
        headers=HEADERS,
    )
    assert resp.status_code == 404

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}/rules",
        headers=HEADERS,
    )
    assert resp.status_code == 404

    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Summary"},
        headers=HEADERS,
    )
    assert resp.status_code == 404


async def test_arag_workflow_cleanup_purges_expired_deleted_workflows(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    workflow_id = "cleanup-test-workflow"
    await create_workflow(arag_kb, arag_api, workflow_id)

    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Summary"},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    deleted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=16
    )
    await arag_api_app.agent_manager.database.execute(
        harness_workflows.update()
        .where(harness_workflows.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_workflows.c.agent_id == arag_kb.uuid)
        .where(harness_workflows.c.workflow_id == workflow_id)
        .values(deleted_at=deleted_at)
    )

    await cleanup_deleted_workflows(
        arag_api_app.agent_manager, older_than=WORKFLOW_PURGE_RETENTION
    )

    workflow = await arag_api_app.agent_manager.database.fetch_one(
        harness_workflows.select()
        .where(harness_workflows.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_workflows.c.agent_id == arag_kb.uuid)
        .where(harness_workflows.c.workflow_id == workflow_id)
    )
    assert workflow is None

    toolkit_row = await arag_api_app.agent_manager.database.fetch_one(
        agent_workflow_toolkits.select()
        .where(agent_workflow_toolkits.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(agent_workflow_toolkits.c.agent_id == arag_kb.uuid)
        .where(agent_workflow_toolkits.c.workflow_id == workflow_id)
    )
    assert toolkit_row is None


async def test_arag_workflow_cleanup_keeps_recent_deleted_workflows(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    workflow_id = "cleanup-recent-test-workflow"
    await create_workflow(arag_kb, arag_api, workflow_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{workflow_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    deleted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=14
    )
    await arag_api_app.agent_manager.database.execute(
        harness_workflows.update()
        .where(harness_workflows.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_workflows.c.agent_id == arag_kb.uuid)
        .where(harness_workflows.c.workflow_id == workflow_id)
        .values(deleted_at=deleted_at)
    )

    await cleanup_deleted_workflows(
        arag_api_app.agent_manager, older_than=WORKFLOW_PURGE_RETENTION
    )

    workflow = await arag_api_app.agent_manager.database.fetch_one(
        harness_workflows.select()
        .where(harness_workflows.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_workflows.c.agent_id == arag_kb.uuid)
        .where(harness_workflows.c.workflow_id == workflow_id)
    )
    assert workflow is not None
    assert workflow["is_deleted"] is True


async def test_arag_workflow_delete_default_is_rejected(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}",
        headers=HEADERS,
    )
    assert resp.status_code == 409

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflows",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert WORKFLOW_ID in {workflow["id"] for workflow in resp.json()}


async def test_arag_workflow_delete_not_found(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/missing-workflow",
        headers=HEADERS,
    )
    assert resp.status_code == 404


async def test_arag_workflow_rules(arag_kb: KnowledgeBoxObj, arag_api: AsyncClient):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/rules",
        json={"rules": ["rule1", "rule2", {"prompt": "rule3"}]},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/rules",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert {"rules": ["rule1", "rule2", {"prompt": "rule3"}]} == resp.json()


async def test_arag_workflow_toolkits_and_harness_crud(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Initial docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    tk_id = resp.json()["id"]

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Initial docs"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits/{tk_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "Updated docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Updated docs"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/harness",
        json={
            "execution_mode": "code",
            "harness_config": {},
            "workflow_code": "res = docs__get_static_context()\noutput(res)\n",
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits/{tk_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert len(resp.json()) == 0


async def test_arag_workflow_toolkit_uuid_validation(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    bad_id = "not-uuid"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits/{bad_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "hola2"},
        headers=HEADERS,
    )
    assert resp.status_code == 422

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/workflow/{WORKFLOW_ID}/toolkits/{bad_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 422
