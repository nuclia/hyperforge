import datetime

import pytest
from httpx import AsyncClient
from nucliadb_models.resource import KnowledgeBoxObj

from hyperforge.db.agents import (
    CONFIGURATION_PURGE_RETENTION,
    agent_configuration_toolkits,
    harness_agent_configurations,
)
from hyperforge.db.configuration_cleanup import cleanup_deleted_configurations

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


async def create_configuration(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, config_id: str
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/configurations",
        json={
            "id": config_id,
            "name": config_id,
            "description": "Agent configuration created for tests",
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
async def test_arag_configuration_create_mcp_parameters(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, extra, expected_parameters
):
    url = f"/api/v2/agent/{arag_kb.uuid}/configurations"
    config_id = "mcp-parameters"
    resp = await arag_api.post(
        url, json={"id": config_id, "name": config_id, **extra}, headers=HEADERS
    )
    assert resp.status_code == 200

    resp = await arag_api.get(url, headers=HEADERS)
    assert resp.status_code == 200
    workflow = next(item for item in resp.json() if item["id"] == config_id)
    assert workflow["parameters"] == expected_parameters
    assert workflow["required"] == []

    default_workflow = next(item for item in resp.json() if item["id"] == WORKFLOW_ID)
    assert default_workflow["parameters"] == DEFAULT_MCP_PARAMETERS
    assert default_workflow["required"] == []


async def test_arag_configuration_delete(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    config_id = "delete-test-workflow"

    await create_configuration(arag_kb, arag_api, config_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert config_id not in {workflow["id"] for workflow in resp.json()}

    row = await arag_api_app.agent_manager.database.fetch_one(
        harness_agent_configurations.select()
        .where(harness_agent_configurations.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_agent_configurations.c.agent_id == arag_kb.uuid)
        .where(harness_agent_configurations.c.config_id == config_id)
    )
    assert row is not None
    assert row["is_deleted"] is True
    assert row["deleted_by"] == HEADERS["X-STF-USER"]
    assert row["deleted_at"] is not None


async def test_arag_configuration_deleted_is_not_actionable(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    config_id = "deleted-action-test-workflow"
    await create_configuration(arag_kb, arag_api, config_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}",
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
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}/rules",
        headers=HEADERS,
    )
    assert resp.status_code == 404

    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Summary"},
        headers=HEADERS,
    )
    assert resp.status_code == 404


async def test_arag_configuration_cleanup_purges_expired_deleted_workflows(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    config_id = "cleanup-test-workflow"
    await create_configuration(arag_kb, arag_api, config_id)

    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Summary"},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    deleted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=16
    )
    await arag_api_app.agent_manager.database.execute(
        harness_agent_configurations.update()
        .where(harness_agent_configurations.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_agent_configurations.c.agent_id == arag_kb.uuid)
        .where(harness_agent_configurations.c.config_id == config_id)
        .values(deleted_at=deleted_at)
    )

    await cleanup_deleted_configurations(
        arag_api_app.agent_manager, older_than=CONFIGURATION_PURGE_RETENTION
    )

    workflow = await arag_api_app.agent_manager.database.fetch_one(
        harness_agent_configurations.select()
        .where(harness_agent_configurations.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_agent_configurations.c.agent_id == arag_kb.uuid)
        .where(harness_agent_configurations.c.config_id == config_id)
    )
    assert workflow is None

    toolkit_row = await arag_api_app.agent_manager.database.fetch_one(
        agent_configuration_toolkits.select()
        .where(agent_configuration_toolkits.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(agent_configuration_toolkits.c.agent_id == arag_kb.uuid)
        .where(agent_configuration_toolkits.c.config_id == config_id)
    )
    assert toolkit_row is None


async def test_arag_configuration_cleanup_keeps_recent_deleted_workflows(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient, arag_api_app
):
    config_id = "cleanup-recent-test-workflow"
    await create_configuration(arag_kb, arag_api, config_id)

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{config_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    deleted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=14
    )
    await arag_api_app.agent_manager.database.execute(
        harness_agent_configurations.update()
        .where(harness_agent_configurations.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_agent_configurations.c.agent_id == arag_kb.uuid)
        .where(harness_agent_configurations.c.config_id == config_id)
        .values(deleted_at=deleted_at)
    )

    await cleanup_deleted_configurations(
        arag_api_app.agent_manager, older_than=CONFIGURATION_PURGE_RETENTION
    )

    workflow = await arag_api_app.agent_manager.database.fetch_one(
        harness_agent_configurations.select()
        .where(harness_agent_configurations.c.account == HEADERS["X-STF-ACCOUNT"])
        .where(harness_agent_configurations.c.agent_id == arag_kb.uuid)
        .where(harness_agent_configurations.c.config_id == config_id)
    )
    assert workflow is not None
    assert workflow["is_deleted"] is True


async def test_arag_configuration_delete_default_is_rejected(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}",
        headers=HEADERS,
    )
    assert resp.status_code == 409

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert WORKFLOW_ID in {workflow["id"] for workflow in resp.json()}


async def test_arag_configuration_delete_not_found(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/missing-workflow",
        headers=HEADERS,
    )
    assert resp.status_code == 404


async def test_arag_configuration_rules(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/rules",
        json={"rules": ["rule1", "rule2", {"prompt": "rule3"}]},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/rules",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert {"rules": ["rule1", "rule2", {"prompt": "rule3"}]} == resp.json()


async def test_arag_configuration_toolkits_and_harness_crud(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    resp = await arag_api.post(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits",
        json={"toolkit": "static", "namespace": "docs", "context": "Initial docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    tk_id = resp.json()["id"]

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Initial docs"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits/{tk_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "Updated docs"},
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert resp.json()[0]["context"] == "Updated docs"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/harness",
        json={
            "execution_mode": "code",
            "harness_config": {},
            "code": "res = docs__get_static_context()\noutput(res)\n",
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits/{tk_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 200

    resp = await arag_api.get(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits",
        headers=HEADERS,
    )
    assert resp.status_code == 200
    assert len(resp.json()) == 0


async def test_arag_configuration_toolkit_uuid_validation(
    arag_kb: KnowledgeBoxObj, arag_api: AsyncClient
):
    bad_id = "not-uuid"

    resp = await arag_api.patch(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits/{bad_id}",
        json={"toolkit": "static", "namespace": "docs", "context": "hola2"},
        headers=HEADERS,
    )
    assert resp.status_code == 422

    resp = await arag_api.delete(
        f"/api/v2/agent/{arag_kb.uuid}/configurations/{WORKFLOW_ID}/toolkits/{bad_id}",
        headers=HEADERS,
    )
    assert resp.status_code == 422
