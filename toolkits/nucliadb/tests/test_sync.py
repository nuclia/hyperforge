"""Tests for NucliaDBSyncToolkit, SyncDriver, and SyncConnection."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import AsyncClient
from hyperforge.configure import (
    GLOBAL_REGISTRY,
    get_driver_config_instance,
    load_all_configurations,
)
from hyperforge.harness import HarnessEventBridge
from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessMessage,
    HarnessTool,
    HarnessToolCall,
    ModelClient,
    ModelDelta,
    ToolCallContext,
    ToolkitRuntime,
    assemble_toolkits,
)
from hyperforge.interaction import Feedback, OAuthAuthenticateURL
from hyperforge.manager import Manager
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig, Rules
from hyperforge.pubsub import UserToAgentInteraction
from nuclia.lib.nua import AsyncNuaClient
from nucliadb_models import SyncMetadata
from pydantic import ValidationError

from hyperforge_nucliadb import (
    NucliaDBSyncToolkit,
    NucliaDBSyncToolkitConfig,
    SyncConnection,
    SyncDriver,
)

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")

KB_E103CAF3_F8CB_4161_A57C_AAD1192D0666 = os.environ.get(
    "KB_E103CAF3_F8CB_4161_A57C_AAD1192D0666"
) or cassette_nua_key("https://europe-1.nuclia.cloud/")

pytestmark = [
    pytest.mark.vcr(ignore_localhost=True),
    pytest.mark.asyncio,
]

DRIVERS_SYNC = [
    {
        "name": "nuclia-sync",
        "provider": "sync",
        "identifier": "nuclia-sync",
        "config": {
            "url": "https://europe-1.stashify.cloud/api",
            "manager": "https://europe-1.stashify.cloud/api",
            "kbid": "e103caf3-f8cb-4161-a57c-aad1192d0666",
            "key": KB_E103CAF3_F8CB_4161_A57C_AAD1192D0666,
            "filters": [],
            "description": "Nuclia Sync source for testing",
            "connection_ids": ["019cade7-c177-77c5-99c2-c8771f85cf91"],
        },
    },
]

SYNC_CONFIG_ID = "019cade7-c177-77c5-99c2-c8771f85cf91"
EXTERNAL_CONNECTION_ID = "019cade7-64ee-7389-bec6-888c8ff8d604"


def _mock_sync_response(
    method: str, url: str, payload: dict[str, Any], status_code: int = 200
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request(method, url),
    )


def _make_call_context(harness: Any) -> ToolCallContext:
    return ToolCallContext(
        harness=harness,
        name="sync__ask",
        id="call-sync",
    )


async def test_sync_connection_defaults_to_hybrid_mode():
    config = {
        "url": "https://example.com",
        "manager": "https://example.com",
        "kbid": "kb",
        "key": "key",
        "description": "test",
        "filters": [],
    }

    assert SyncConnection(**config).connection_ids == []
    with pytest.raises(ValidationError):
        SyncConnection(**config, connection_ids=[" "])


async def test_sync_driver_lazily_resolves_and_caches_connection():
    config = SyncConnection(
        url="https://example.com",
        manager="https://example.com",
        kbid="00000000-0000-0000-0000-000000000010",
        key="key",
        description="test",
        filters=[],
    )
    client = AsyncMock(spec=AsyncClient)
    client.get.side_effect = [
        _mock_sync_response(
            "GET",
            f"https://example.com/sync_config/{SYNC_CONFIG_ID}",
            {"external_connection": {"id": EXTERNAL_CONNECTION_ID}},
        ),
        _mock_sync_response(
            "GET",
            f"https://example.com/external_connection/{EXTERNAL_CONNECTION_ID}",
            {
                "id": EXTERNAL_CONNECTION_ID,
                "kb_id": "00000000-0000-0000-0000-000000000010",
                "created_by": "00000000-0000-0000-0000-000000000001",
                "created_at": "2024-01-01T00:00:00Z",
                "updated_at": "2024-01-01T00:00:00Z",
                "provider": "sharefile_oauth",
            },
        ),
    ]
    driver = SyncDriver.model_construct(
        provider="sync",
        name="sync",
        config=config,
        async_driver=client,
        information={},
        sync_configs={},
        driver=MagicMock(),
        manager=MagicMock(),
        _synonyms=None,
    )

    first = await driver.resolve_sync_config(SYNC_CONFIG_ID)
    second = await driver.resolve_sync_config(SYNC_CONFIG_ID)

    assert first is second
    assert first.provider.value == "sharefile_oauth"
    assert client.get.await_count == 2


async def test_sync_driver_does_not_expand_configured_allowlist():
    config = SyncConnection(
        url="https://example.com",
        manager="https://example.com",
        kbid="00000000-0000-0000-0000-000000000010",
        key="key",
        description="test",
        filters=[],
        connection_ids=[SYNC_CONFIG_ID],
    )
    client = AsyncMock(spec=AsyncClient)
    driver = SyncDriver.model_construct(
        provider="sync",
        name="sync",
        config=config,
        async_driver=client,
        information={},
        sync_configs={},
        driver=MagicMock(),
        manager=MagicMock(),
        _synonyms=None,
    )

    with pytest.raises(ValueError, match="not configured"):
        await driver.resolve_sync_config(EXTERNAL_CONNECTION_ID)
    client.get.assert_not_awaited()


async def test_sync_driver_validate_resources_maps_file_ids_to_resource_uuids():
    config = SyncConnection(
        url="https://example.com",
        manager="https://example.com",
        kbid="00000000-0000-0000-0000-000000000010",
        key="key",
        description="test",
        filters=[],
    )
    client = AsyncMock(spec=AsyncClient)
    client.post.return_value = _mock_sync_response(
        "POST",
        f"https://example.com/sync_config/{SYNC_CONFIG_ID}/validate_resources",
        {"valid_resources": [{"file_id": "file-1"}]},
    )
    driver = SyncDriver.model_construct(
        provider="sync",
        name="sync",
        config=config,
        async_driver=client,
        information={},
        sync_configs={},
        driver=MagicMock(),
        manager=MagicMock(),
        _synonyms=None,
    )
    meta_1 = SyncMetadata(
        file_id="file-1", auth_provider="sharefile_oauth", content_hash="h1"
    )
    meta_2 = SyncMetadata(
        file_id="file-2", auth_provider="sharefile_oauth", content_hash="h2"
    )

    valid = await driver.validate_resources(
        ["rid-1", "rid-2"],
        credentials="tok",
        connection_id=EXTERNAL_CONNECTION_ID,
        sync_config_id=SYNC_CONFIG_ID,
        sync_metadata_by_resource={"rid-1": meta_1, "rid-2": meta_2},
    )
    assert valid == ["rid-1"]


async def test_configured_source_ignores_resources_outside_allowlist():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    resources = [
        SimpleNamespace(id="public-resource", origin=None),
        SimpleNamespace(
            id="other-connection-resource",
            origin=SimpleNamespace(
                source_id="sync_config_00000000-0000-0000-0000-000000000001",
                sync_metadata=SimpleNamespace(),
            ),
        ),
    ]
    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[SYNC_CONFIG_ID]),
        sync_configs={SYNC_CONFIG_ID: [EXTERNAL_CONNECTION_ID]},
        information={},
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(side_effect=resources)),
        resolve_sync_config=AsyncMock(),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        [r.id for r in resources],
        "query",
    )

    assert authorized == []
    fake_harness.request_feedback.assert_not_awaited()
    driver.resolve_sync_config.assert_not_awaited()


async def test_hybrid_dynamic_connection_is_authorized():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    meta = SyncMetadata(
        file_id="file-1", auth_provider="sharefile_oauth", content_hash="hash-1"
    )
    resource = SimpleNamespace(
        id="connected-resource",
        origin=SimpleNamespace(
            source_id=f"sync_config_{SYNC_CONFIG_ID}",
            sync_metadata=meta,
        ),
    )
    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[]),
        sync_configs={SYNC_CONFIG_ID: [EXTERNAL_CONNECTION_ID]},
        information={
            EXTERNAL_CONNECTION_ID: SimpleNamespace(provider="sharefile_oauth")
        },
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(return_value=resource)),
        validate_resources=AsyncMock(return_value=["connected-resource"]),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(
            return_value=json.dumps(
                {
                    "existing_credentials": {
                        SYNC_CONFIG_ID: {EXTERNAL_CONNECTION_ID: "credential"}
                    }
                }
            )
        ),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        ["connected-resource"],
        "query",
    )

    assert authorized == ["connected-resource"]
    driver.validate_resources.assert_awaited_once()


async def test_hybrid_dynamic_connection_ignores_unrequested_credentials():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    meta = SyncMetadata(
        file_id="file-1", auth_provider="sharefile_oauth", content_hash="hash-1"
    )
    resource = SimpleNamespace(
        id="connected-resource",
        origin=SimpleNamespace(
            source_id=f"sync_config_{SYNC_CONFIG_ID}",
            sync_metadata=meta,
        ),
    )
    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[]),
        sync_configs={SYNC_CONFIG_ID: [EXTERNAL_CONNECTION_ID]},
        information={
            EXTERNAL_CONNECTION_ID: SimpleNamespace(provider="sharefile_oauth")
        },
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(return_value=resource)),
        validate_resources=AsyncMock(return_value=["connected-resource"]),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(
            return_value=json.dumps(
                {
                    "existing_credentials": {
                        SYNC_CONFIG_ID: {EXTERNAL_CONNECTION_ID: "credential"},
                        "00000000-0000-0000-0000-000000000002": {
                            "unrequested-connection": "credential"
                        },
                    }
                }
            )
        ),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        ["connected-resource"],
        "query",
    )

    assert authorized == ["connected-resource"]
    driver.validate_resources.assert_awaited_once()


async def test_hybrid_resources_without_connections_skip_authorization():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    resource = SimpleNamespace(id="public-resource", origin=None)
    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[]),
        sync_configs={},
        information={},
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(return_value=resource)),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        ["public-resource"],
        "query",
    )

    assert authorized == ["public-resource"]
    fake_harness.request_feedback.assert_not_awaited()


async def test_hybrid_resources_authorize_only_valid_sync_origins():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    meta = SyncMetadata(
        file_id="file-1", auth_provider="sharefile_oauth", content_hash="hash-1"
    )
    resources = [
        SimpleNamespace(id="public-resource", origin=None),
        SimpleNamespace(
            id="connected-resource",
            origin=SimpleNamespace(
                source_id=f"sync_config_{SYNC_CONFIG_ID}",
                sync_metadata=meta,
            ),
        ),
        SimpleNamespace(
            id="missing-metadata",
            origin=SimpleNamespace(
                source_id=f"sync_config_{SYNC_CONFIG_ID}", sync_metadata=None
            ),
        ),
        SimpleNamespace(
            id="invalid-connection",
            origin=SimpleNamespace(
                source_id="sync_config_not-a-uuid",
                sync_metadata=meta,
            ),
        ),
    ]
    sync_configs: dict[str, list[str]] = {}
    information: dict[str, Any] = {}

    async def resolve_sync_config(sync_config_id: str):
        if sync_config_id == "not-a-uuid":
            raise ValueError("invalid sync config")
        sync_configs[sync_config_id] = [EXTERNAL_CONNECTION_ID]
        information[EXTERNAL_CONNECTION_ID] = SimpleNamespace(
            provider="sharefile_oauth"
        )
        return information[EXTERNAL_CONNECTION_ID]

    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[]),
        sync_configs=sync_configs,
        information=information,
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(side_effect=resources)),
        resolve_sync_config=AsyncMock(side_effect=resolve_sync_config),
        validate_resources=AsyncMock(return_value=["connected-resource"]),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(
            return_value=json.dumps(
                {
                    "existing_credentials": {
                        SYNC_CONFIG_ID: {EXTERNAL_CONNECTION_ID: "credential"}
                    }
                }
            )
        ),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        [r.id for r in resources],
        "query",
    )

    assert authorized == ["public-resource", "connected-resource"]
    driver.validate_resources.assert_awaited_once()


async def test_hybrid_resource_with_sync_metadata_and_invalid_source_is_excluded():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["source"], namespace="sync")
    )
    resource = SimpleNamespace(
        id="invalid-sync-resource",
        origin=SimpleNamespace(
            source_id=None,
            sync_metadata=SimpleNamespace(),
        ),
    )
    driver = SimpleNamespace(
        config=SimpleNamespace(kbid="kb", connection_ids=[]),
        sync_configs={},
        information={},
        driver=SimpleNamespace(get_resource_by_id=AsyncMock(return_value=resource)),
        resolve_sync_config=AsyncMock(),
    )
    fake_harness = SimpleNamespace(
        request_feedback=AsyncMock(),
        emit=AsyncMock(),
        execution_context={},
    )

    authorized = await tk._filter_authorized_resources(
        _make_call_context(fake_harness),
        "source",
        driver,  # type: ignore[arg-type]
        ["invalid-sync-resource"],
        "query",
    )

    assert authorized == []
    driver.resolve_sync_config.assert_not_awaited()
    fake_harness.request_feedback.assert_not_awaited()


async def test_sync_toolkit_skills():
    tk = await NucliaDBSyncToolkit.from_config(
        NucliaDBSyncToolkitConfig(sources=["nuclia-sync"], namespace="sync")
    )
    _, skills = await assemble_toolkits([tk], ToolkitRuntime())
    assert [s.name for s in skills] == [
        "sync-nucliadb-search-guide",
        "sync-nucliadb-sync-guide",
    ]


class _ScriptedSyncLoopModel(ModelClient):
    def __init__(self, question: str) -> None:
        self._question = question
        self._turn = 0

    async def stream(
        self,
        *,
        model: str,
        reasoning_effort: str | None,
        messages: list[HarnessMessage],
        tools: list[HarnessTool[Any, Any]],
        execution_context: dict[str, Any],
    ) -> AsyncIterator[ModelDelta]:
        del model, reasoning_effort, messages, tools, execution_context
        self._turn += 1
        if self._turn == 1:
            yield ModelDelta(
                tool_calls=[
                    HarnessToolCall(
                        id="call-sync-1",
                        name="sync__ask",
                        arguments={"question": self._question},
                    )
                ],
                input_tokens=80,
                output_tokens=15,
            )
        else:
            yield ModelDelta(
                text="New employees at ADP include Vamshi Shanigala and Nathan Van Gheem.",
                input_tokens=150,
                output_tokens=25,
            )


async def test_sync_agent():
    sync_driver_config = DRIVERS_SYNC[0]["config"]
    sync_base_url = f"{sync_driver_config['url']}/v1/kb/{sync_driver_config['kbid']}"  # type: ignore[index]

    async def mock_sync_get(url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        resolved_url = url if url.startswith("http") else f"{sync_base_url}{url}"
        if resolved_url.endswith(f"/sync_config/{SYNC_CONFIG_ID}"):
            return _mock_sync_response(
                "GET",
                resolved_url,
                {"external_connection": {"id": EXTERNAL_CONNECTION_ID}},
            )
        if resolved_url.endswith(f"/external_connection/{EXTERNAL_CONNECTION_ID}"):
            return _mock_sync_response(
                "GET",
                resolved_url,
                {
                    "id": EXTERNAL_CONNECTION_ID,
                    "kb_id": sync_driver_config["kbid"],  # type: ignore[index]
                    "created_by": "00000000-0000-0000-0000-000000000001",
                    "created_at": "2024-01-01T00:00:00Z",
                    "updated_at": "2024-01-01T00:00:00Z",
                    "provider": "sharefile_oauth",
                },
            )
        raise AssertionError(f"Unexpected sync GET request: {resolved_url}")

    async def mock_sync_connect(*args: Any, **kwargs: Any) -> AsyncMock:
        client = AsyncMock(spec=AsyncClient)
        client.get.side_effect = mock_sync_get
        return client

    async def mock_get_oauth_url(*args: Any, **kwargs: Any) -> str:
        return "https://sharefile.example.com/oauth"

    async def mock_validate_resources(
        self: Any,
        resource_ids: list[str],
        credentials: str,
        connection_id: str,
        sync_config_id: str,
        sync_metadata_by_resource: dict[str, Any],
    ) -> list[str]:
        assert credentials == '{"credentials": "creds"}'
        assert connection_id == EXTERNAL_CONNECTION_ID
        assert sync_config_id == SYNC_CONFIG_ID
        assert sync_metadata_by_resource
        return resource_ids

    GLOBAL_REGISTRY.clear()
    load_all_configurations("hyperforge_nucliadb")

    feedbacks: list[Feedback] = []
    oauths: list[OAuthAuthenticateURL] = []
    oauth_ready = asyncio.Event()
    oauth_answer: list[str] = []

    async def oauth_callback_fn(question_id: str, oauth_uuid: str) -> str | None:
        del question_id, oauth_uuid
        await asyncio.wait_for(oauth_ready.wait(), timeout=5.0)
        return oauth_answer.pop()

    async def oauth(obj: OAuthAuthenticateURL) -> None:
        oauths.append(obj)
        if "sharefile" in obj.oauth_url:
            oauth_answer.append('{"credentials": "creds"}')
            oauth_ready.set()

    async def feedback(obj: Feedback) -> UserToAgentInteraction | None:
        feedbacks.append(obj)
        if obj.question == "Get credentials":
            return UserToAgentInteraction(
                request_id=obj.request_id,
                response=json.dumps({"existing_credentials": {}}),
            )
        return None

    with (
        patch(
            "hyperforge_nucliadb.sync.driver.sync_connect",
            new=mock_sync_connect,
        ),
        patch(
            "hyperforge_nucliadb.sync.driver.SyncDriver.get_oauth_url",
            new=mock_get_oauth_url,
        ),
        patch(
            "hyperforge_nucliadb.sync.driver.SyncDriver.validate_resources",
            new=mock_validate_resources,
        ),
    ):
        nua = AsyncNuaClient(region="europe-1", account="test", token=NUA_KEY)
        manager = await Manager.from_config(
            drivers=[get_driver_config_instance(d) for d in DRIVERS_SYNC],
            nua=nua,
        )
        tk = await NucliaDBSyncToolkit.from_config(
            NucliaDBSyncToolkitConfig(
                sources=["nuclia-sync"],
                namespace="sync",
                title="Nuclia Sync",
            )
        )
        tools, skills = await assemble_toolkits(
            [tk],
            runtime=ToolkitRuntime(
                drivers=manager.drivers,
                execution_context={"manager": manager},
            ),
        )

        question = "New employees at ADP"
        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="default",
            workflow_id="default",
            rules=Rules(),
        )
        session.init("sync-session")
        question_memory = session.start_question(question)
        question_memory.set_feedback_fn(feedback)
        question_memory.set_oauth_fn(oauth)
        question_memory.set_oauth_callback_fn(oauth_callback_fn)

        harness = AgentHarness(
            model="chatgpt-azure-4o-mini",
            model_client=_ScriptedSyncLoopModel(question),
            tools=tools,
            skills=skills,
            conversation_id="sync-session",
            execution_context={
                "manager": manager,
                "drivers": manager.drivers,
                "memory": question_memory,
            },
        )
        bridge = HarnessEventBridge(harness, question_memory)
        try:
            async with harness:
                async for ev in harness.run(question):
                    await bridge.handle_event(ev)
            await bridge.finalize()
        finally:
            await manager.aclose()

    assert len(feedbacks) == 1
    assert feedbacks[0].question == "Get credentials"
    assert len(oauths) == 1
    assert oauths[0].oauth_url == "https://sharefile.example.com/oauth"
    assert len(question_memory.contexts) == 1
    ctx = question_memory.contexts[0]
    assert ctx.summary and "Vamshi Shanigala" in ctx.summary
    assert len(ctx.chunks) > 0
    assert ctx.chunks[0].source == "nuclia-sync"
