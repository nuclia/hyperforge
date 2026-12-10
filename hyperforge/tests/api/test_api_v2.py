"""Comprehensive Docker-free test suite for Hyperforge `/api/v2/` and unified `harness_*` storage."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
import uvicorn
from cryptography.fernet import Fernet
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from nucliadb_models import ResourceCreated
from nucliadb_models.resource import Resource, ResourceList
from sqlalchemy import create_engine, text
from starlette.authentication import AuthCredentials
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.requests import HTTPConnection
from websockets.asyncio.client import connect

import hyperforge.configure
from hyperforge.api import v2
from hyperforge.api.authentication import User
from hyperforge.api.models import (
    AgentRole,
    InteractionOperation,
    InteractionRequest,
    StashRoles,
)
from hyperforge.api.settings import Settings as ApiSettings
from hyperforge.broker.local import LocalBroker
from hyperforge.configure import GLOBAL_REGISTRY, load_entry_point_plugins
from hyperforge.db.agents import AgentManager
from hyperforge.db.encryption import decrypt_data
from hyperforge.db.settings import DataManagerSettings
from hyperforge.engine import main as engine_main
from hyperforge.harness_sdk import AuditDecisionRecord, AuditEpisode, AuditTrajectory
from hyperforge.interaction import AnswerOperation, AragAnswer
from hyperforge.models import MemoryConfig, NucliaDBMemoryConfig, Rules
from hyperforge.prompts import PromptConfig
from hyperforge.standalone.app import StandaloneApplication
from hyperforge.standalone.config import StandaloneConfig
from hyperforge.standalone.settings import StandaloneSettings

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Lightweight SQLite async adapter matching `databases.Database`
# ---------------------------------------------------------------------------


class _RowMapping:
    def __init__(self, data: dict[str, Any]) -> None:
        self._mapping = data

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return list(self._mapping.values())[key]
        return self._mapping[key]


class _SQLiteAsyncDatabase:
    def __init__(self, engine: sa.Engine) -> None:
        self.engine = engine
        self._conn = engine.connect()

    async def connect(self) -> None:
        pass

    async def disconnect(self) -> None:
        self._conn.close()

    @asynccontextmanager
    async def transaction(self):
        yield

    def _compile_stmt(self, query: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(query, str):
            return query, {}
        named_dialect = sa.dialects.sqlite.dialect(paramstyle="named")
        compiled = query.compile(
            dialect=named_dialect, compile_kwargs={"render_postcompile": True}
        )
        params: dict[str, Any] = {}
        for k, v in (compiled.params or {}).items():
            params[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        return str(compiled), params

    async def execute(self, query: Any, values: dict[str, Any] | None = None) -> Any:
        if (
            isinstance(query, sa.sql.Insert)
            and "id" not in query.compile().params
            and "id" in query.table.c
            and isinstance(query.table.c.id.type, sa.dialects.postgresql.UUID)
        ):
            gen_id = str(uuid4())
            query = query.values(id=gen_id)
            sql, params = self._compile_stmt(query)
            self._conn.execute(text(sql), params)
            self._conn.commit()
            return gen_id
        sql, params = self._compile_stmt(query)
        if values:
            params.update(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list)) else v
                    for k, v in values.items()
                }
            )
        self._conn.execute(text(sql), params)
        self._conn.commit()
        return None

    async def fetch_one(
        self, query: Any, values: dict[str, Any] | None = None
    ) -> _RowMapping | None:
        rows = await self.fetch_all(query, values)
        return rows[0] if rows else None

    async def fetch_all(
        self, query: Any, values: dict[str, Any] | None = None
    ) -> list[_RowMapping]:
        sql, params = self._compile_stmt(query)
        if values:
            params.update(values)
        res = self._conn.execute(text(sql), params)
        keys = list(res.keys())
        return [_RowMapping(dict(zip(keys, row))) for row in res.fetchall()]


def _create_harness_sqlite_tables(conn: sa.Connection) -> None:
    conn.connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE harness_agents (
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            rules TEXT NOT NULL,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            memory TEXT NOT NULL,
            description TEXT,
            title TEXT,
            instructions TEXT,
            PRIMARY KEY (account, agent_id)
        );
        CREATE TABLE harness_agent_configurations (
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT,
            parameters TEXT,
            required TEXT,
            rules TEXT,
            execution_mode TEXT NOT NULL DEFAULT 'loop',
            harness_config TEXT NOT NULL DEFAULT '{}',
            code TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            is_deleted BOOLEAN NOT NULL DEFAULT 0,
            deleted_by TEXT,
            deleted_at TIMESTAMP,
            PRIMARY KEY (account, agent_id, config_id),
            FOREIGN KEY (account, agent_id) REFERENCES harness_agents (account, agent_id) ON DELETE CASCADE
        );
        CREATE TABLE agent_configuration_toolkits (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            namespace TEXT NOT NULL,
            toolkit TEXT NOT NULL,
            title TEXT,
            lazy_load BOOLEAN NOT NULL DEFAULT 0,
            ingest_skills BOOLEAN NOT NULL DEFAULT 1,
            config TEXT NOT NULL DEFAULT '{}',
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            UNIQUE (account, agent_id, config_id, namespace),
            FOREIGN KEY (account, agent_id, config_id) REFERENCES harness_agent_configurations (account, agent_id, config_id) ON DELETE CASCADE
        );
        CREATE TABLE agent_skills (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            skill_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            instructions TEXT NOT NULL,
            allowed_tools TEXT NOT NULL DEFAULT '[]',
            code_examples TEXT NOT NULL DEFAULT '[]',
            preload BOOLEAN NOT NULL DEFAULT 0,
            meta TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            UNIQUE (account, agent_id, skill_id),
            FOREIGN KEY (account, agent_id) REFERENCES harness_agents (account, agent_id) ON DELETE CASCADE
        );
        CREATE TABLE harness_agent_prompts (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT NOT NULL,
            prompt TEXT NOT NULL,
            arguments TEXT,
            icons TEXT,
            meta TEXT,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            FOREIGN KEY (account, agent_id) REFERENCES harness_agents (account, agent_id) ON DELETE CASCADE
        );
        CREATE TABLE harness_agent_drivers (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            driver TEXT NOT NULL,
            provider TEXT NOT NULL,
            identifier TEXT NOT NULL,
            config TEXT NOT NULL,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            modified TIMESTAMP,
            UNIQUE (account, agent_id, identifier),
            FOREIGN KEY (account, agent_id) REFERENCES harness_agents (account, agent_id) ON DELETE CASCADE
        );
        CREATE TABLE procedural_graphs (
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            active_version_id TEXT,
            guidance_config TEXT NOT NULL DEFAULT '{}',
            evolution_config TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            modified_at TEXT,
            PRIMARY KEY (account, agent_id, config_id),
            FOREIGN KEY (account, agent_id, config_id) REFERENCES harness_agent_configurations (account, agent_id, config_id) ON DELETE CASCADE
        );
        CREATE TABLE procedural_graph_versions (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            version_number INTEGER NOT NULL,
            fingerprint TEXT NOT NULL,
            parent_version_id TEXT,
            graph TEXT NOT NULL,
            edits_from_parent TEXT,
            status TEXT NOT NULL,
            source TEXT NOT NULL,
            validation_score REAL,
            validation_metrics TEXT NOT NULL DEFAULT '{}',
            diagnostics TEXT,
            evolution_run_id TEXT,
            created_by TEXT,
            comment TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE procedural_evolution_runs (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            base_version_id TEXT NOT NULL,
            retained_version_id TEXT,
            status TEXT NOT NULL,
            mode TEXT NOT NULL,
            provenance TEXT NOT NULL DEFAULT '{}',
            rounds_completed INTEGER NOT NULL DEFAULT 0,
            total_rounds INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            error TEXT
        );
        CREATE TABLE harness_audit_episodes (
            id TEXT PRIMARY KEY,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            turn_id TEXT NOT NULL,
            execution_mode TEXT NOT NULL,
            graph_version_id TEXT,
            graph_fingerprint TEXT,
            model TEXT NOT NULL,
            query TEXT NOT NULL,
            final_output TEXT,
            outcome_status TEXT NOT NULL,
            total_steps INTEGER NOT NULL DEFAULT 0,
            total_tool_calls INTEGER NOT NULL DEFAULT 0,
            input_tokens REAL NOT NULL DEFAULT 0.0,
            output_tokens REAL NOT NULL DEFAULT 0.0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            reward REAL,
            reward_source TEXT,
            reward_breakdown TEXT NOT NULL DEFAULT '{}',
            metadata TEXT NOT NULL DEFAULT '{}',
            error TEXT,
            created_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE harness_audit_decisions (
            id TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            config_id TEXT NOT NULL,
            step_index INTEGER NOT NULL,
            decision_id TEXT NOT NULL,
            decision_type TEXT NOT NULL,
            active_node TEXT,
            graph_scope TEXT NOT NULL,
            candidate_node_ids TEXT NOT NULL DEFAULT '[]',
            traversed_edge TEXT,
            guidance_text TEXT,
            guidance_status TEXT,
            action_name TEXT,
            action_arguments TEXT,
            observation_summary TEXT,
            action_status TEXT NOT NULL,
            error TEXT,
            step_reward REAL,
            input_tokens REAL NOT NULL DEFAULT 0.0,
            output_tokens REAL NOT NULL DEFAULT 0.0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            decision_cache_key TEXT,
            trace_id TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE harness_conversations (
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            id TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            metadata TEXT NOT NULL DEFAULT '{}',
            created_datetime TIMESTAMP NOT NULL,
            updated_datetime TIMESTAMP NOT NULL,
            PRIMARY KEY (account, agent_id, id)
        );
        CREATE TABLE harness_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            turn_id TEXT,
            harness_agent_id TEXT,
            parent_agent_id TEXT,
            parent_call_id TEXT,
            category TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            metadata TEXT NOT NULL DEFAULT '{}',
            type TEXT NOT NULL,
            created_datetime TIMESTAMP NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE harness_memories (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            account TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            id TEXT NOT NULL,
            scope TEXT NOT NULL,
            text TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}',
            created_datetime TIMESTAMP NOT NULL
        );
        """
    )


class _AllRolesAuthBackend:
    async def authenticate(self, conn: HTTPConnection):
        return (
            AuthCredentials(
                [
                    StashRoles.OWNER,
                    StashRoles.MEMBER,
                    StashRoles.CONTRIBUTOR,
                    AgentRole.MEMBER,
                ]
            ),
            User(username="tester"),
        )


HEADERS = {
    "X-STF-USER": "alice",
    "X-STF-ACCOUNT": "acc-1",
    "X-STF-ACCOUNT-TYPE": "v3enterprise",
}


@pytest.fixture
async def v2_test_env(monkeypatch):
    monkeypatch.setenv("ENCRYPTION_SECRET_KEY", Fernet.generate_key().decode())
    GLOBAL_REGISTRY.clear()
    load_entry_point_plugins()
    for mod in ("hyperforge_nucliadb", "hyperforge_mcp"):
        hyperforge.configure.scan(mod)
        hyperforge.configure.load_all_configurations(mod)

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        _create_harness_sqlite_tables(conn)

    db = _SQLiteAsyncDatabase(engine)
    manager = AgentManager(
        database=db,  # type: ignore[arg-type]
        settings=DataManagerSettings(postgresql_dsn="postgresql://localhost/unused"),
    )
    await manager.add_agent(
        account="acc-1",
        agent_id="agent-1",
        memory=MemoryConfig(
            nucliadb=NucliaDBMemoryConfig(url="http://nucliadb", kbid="kb-1")
        ),
        rules=Rules(rules=["Global rule"]),
    )
    await manager.add_agent(
        account="acc-1",
        agent_id="agent-no-mem",
        memory=MemoryConfig(),
        rules=Rules(rules=[]),
    )

    app = FastAPI()
    app.settings = ApiSettings(running_environment="test")  # type: ignore[attr-defined]
    app.agent_manager = manager  # type: ignore[attr-defined]
    app.arag_writer = AsyncMock()  # type: ignore[attr-defined]
    app.arag_reader = AsyncMock()  # type: ignore[attr-defined]
    app.broker = LocalBroker(keepalive_ms=5000)  # type: ignore[attr-defined]
    app._agents_cfg = {}  # type: ignore[attr-defined]
    app.include_router(v2.router)
    app.add_middleware(AuthenticationMiddleware, backend=_AllRolesAuthBackend())

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client, app, manager, db

    await db.disconnect()


async def test_v2_schema_only_exposes_drivers_toolkits_and_skills_and_v1_is_404(
    v2_test_env,
):
    client, _, _, _ = v2_test_env

    resp = await client.get("/api/v2/agent/agent-1/schema", headers=HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"drivers", "toolkits", "skills"}
    assert "agents" not in body
    assert "static" in body["toolkits"]
    assert "nucliadb" in body["drivers"]

    # Every legacy v1 and 4-stage endpoint must return 404
    for legacy_path in (
        "/api/v1/agent/agent-1/schema",
        "/api/v1/agent/agent-1/workflows",
        "/api/v1/agent/agent-1/prompts",
        "/api/v2/agent/agent-1/configurations/default/preprocess",
        "/api/v2/agent/agent-1/configurations/default/context",
        "/api/v2/agent/agent-1/configurations/default/generation",
        "/api/v2/agent/agent-1/configurations/default/postprocess",
    ):
        r = await client.get(legacy_path, headers=HEADERS)
        assert r.status_code == 404, (
            f"Expected 404 for {legacy_path}, got {r.status_code}"
        )


async def test_v2_agents_rules_drivers_and_skills_crud(v2_test_env):
    client, _, _, db = v2_test_env

    # Rules
    r_post = await client.post(
        "/api/v2/agent/agent-1/rules",
        headers=HEADERS,
        json={"rules": ["Rule A", {"prompt": "Rule B"}]},
    )
    assert r_post.status_code == 200
    r_get = await client.get("/api/v2/agent/agent-1/rules", headers=HEADERS)
    assert r_get.status_code == 200
    assert r_get.json() == {"rules": ["Rule A", {"prompt": "Rule B"}]}

    # Drivers (stored in `harness_agent_drivers` with encrypted secret fields)
    drv_resp = await client.post(
        "/api/v2/agent/agent-1/drivers",
        headers=HEADERS,
        json={
            "provider": "nucliadb",
            "name": "Docs KB",
            "identifier": "docs-kb",
            "config": {
                "url": "http://nucliadb",
                "manager": "http://manager",
                "key": "super-secret-kb-key",
                "kbid": "kb-123",
                "description": "Primary docs",
                "filters": [],
            },
        },
    )
    assert drv_resp.status_code == 200
    drv_id = drv_resp.json()["id"]

    raw_row = await db.fetch_one(
        "SELECT config FROM harness_agent_drivers WHERE id = :id", {"id": drv_id}
    )
    assert raw_row is not None
    stored_cfg = json.loads(raw_row["config"])
    assert stored_cfg["key"] != "super-secret-kb-key"
    assert decrypt_data(stored_cfg["key"]) == "super-secret-kb-key"

    list_drv = await client.get("/api/v2/agent/agent-1/drivers", headers=HEADERS)
    assert list_drv.status_code == 200
    assert len(list_drv.json()) == 1
    assert "key" not in list_drv.json()[0]["config"]["config"]

    patch_drv = await client.patch(
        f"/api/v2/agent/agent-1/driver/{drv_id}",
        headers=HEADERS,
        json={
            "provider": "nucliadb",
            "name": "Updated Docs KB",
            "identifier": "docs-kb",
            "config": {
                "url": "http://nucliadb-v2",
                "manager": "http://manager",
                "kbid": "kb-123",
                "description": "Updated docs",
                "filters": ["f1"],
            },
        },
    )
    assert patch_drv.status_code == 200

    del_drv = await client.delete(
        f"/api/v2/agent/agent-1/driver/{drv_id}", headers=HEADERS
    )
    assert del_drv.status_code == 200
    assert (
        await client.get("/api/v2/agent/agent-1/drivers", headers=HEADERS)
    ).json() == []

    # Skills
    sk_post = await client.post(
        "/api/v2/agent/agent-1/skills",
        headers=HEADERS,
        json={
            "name": "triage-sop",
            "description": "Incident triage procedure",
            "instructions": "Always check metrics before escalating.",
            "preload": True,
        },
    )
    assert sk_post.status_code == 200

    sk_patch = await client.patch(
        "/api/v2/agent/agent-1/skills/triage-sop",
        headers=HEADERS,
        json={
            "name": "triage-sop",
            "description": "Updated SOP",
            "instructions": "Check logs and metrics first.",
            "license": "Apache-2.0",
            "resources": {"references/checklist.md": "1. Check alerts."},
            "preload": False,
        },
    )
    assert sk_patch.status_code == 200
    sk_list = await client.get("/api/v2/agent/agent-1/skills", headers=HEADERS)
    assert sk_list.json()[0]["description"] == "Updated SOP"
    assert sk_list.json()[0]["license"] == "Apache-2.0"
    assert sk_list.json()[0]["resources"] == {
        "references/checklist.md": "1. Check alerts."
    }

    assert (
        await client.delete("/api/v2/agent/agent-1/skills/triage-sop", headers=HEADERS)
    ).status_code == 200
    assert (
        await client.get("/api/v2/agent/agent-1/skills", headers=HEADERS)
    ).json() == []


async def test_v2_harness_agent_configurations_loop_and_code_modes_and_validation(
    v2_test_env,
):
    client, _, manager, _ = v2_test_env

    # 1) Create a `loop` mode workflow + attach toolkits
    loop_resp = await client.post(
        "/api/v2/agent/agent-1/configurations",
        headers=HEADERS,
        json={
            "id": "research_loop",
            "name": "Research Loop",
            "description": "Iterative Harness loop with toolkits",
            "execution_mode": "loop",
            "harness_config": {
                "model": "chatgpt-4.1",
                "system_prompt": "Use the static toolkit to answer.",
                "codemode_enabled": True,
            },
        },
    )
    assert loop_resp.status_code == 200

    get_loop = await client.get(
        "/api/v2/agent/agent-1/configurations/research_loop", headers=HEADERS
    )
    assert get_loop.status_code == 200
    assert get_loop.json()["execution_mode"] == "loop"
    assert get_loop.json()["harness_config"]["model"] == "chatgpt-4.1"

    tk_resp = await client.post(
        "/api/v2/agent/agent-1/configurations/research_loop/toolkits",
        headers=HEADERS,
        json={
            "toolkit": "static",
            "namespace": "handbook",
            "context": "Hyperforge v2 runs 100% on AgentHarness.",
        },
    )
    assert tk_resp.status_code == 200

    loop_cfg = await manager.get_agent_config(
        "acc-1", "agent-1", config_id="research_loop"
    )
    assert loop_cfg.execution_mode == "loop"
    assert loop_cfg.model == "chatgpt-4.1"
    assert loop_cfg.codemode_enabled is True
    assert [t.namespace for t in loop_cfg.toolkits] == ["handbook"]

    # 2) Create a `code` mode workflow + execute it end-to-end via `engine.main`
    code_resp = await client.post(
        "/api/v2/agent/agent-1/configurations",
        headers=HEADERS,
        json={
            "id": "deterministic_code",
            "name": "Deterministic Code",
            "description": "Zero-LLM Code Mode pipeline",
            "execution_mode": "code",
            "code": (
                "res = kb__get_static_context()\n"
                "chunk_text = res['contexts'][0]['chunks'][0]['text']\n"
                "output({'answer': 'Verified: ' + chunk_text, 'contexts': res['contexts']})\n"
            ),
        },
    )
    assert code_resp.status_code == 200

    await client.post(
        "/api/v2/agent/agent-1/configurations/deterministic_code/toolkits",
        headers=HEADERS,
        json={
            "toolkit": "static",
            "namespace": "kb",
            "context": "Code Mode v2 works!",
        },
    )

    code_cfg = await manager.get_agent_config(
        "acc-1", "agent-1", default_memory=True, config_id="deterministic_code"
    )
    qmem = await engine_main(
        retrieval_config=code_cfg,
        question="Run deterministic pipeline",
    )
    assert qmem.final_answer == "Verified: Code Mode v2 works!"

    # 3) Validation errors (422) for invalid `loop` or `code` configurations
    # Missing code in code mode
    bad_code_missing = await client.post(
        "/api/v2/agent/agent-1/configurations",
        headers=HEADERS,
        json={"id": "bad1", "name": "Bad 1", "execution_mode": "code"},
    )
    assert bad_code_missing.status_code == 422

    # Disallowed import in code
    bad_code_import = await client.patch(
        "/api/v2/agent/agent-1/configurations/default/harness",
        headers=HEADERS,
        json={
            "execution_mode": "code",
            "code": "import os\noutput(os.getcwd())\n",
        },
    )
    assert bad_code_import.status_code == 422

    # RestrictedPython underscore violation in code
    bad_code_restricted = await client.patch(
        "/api/v2/agent/agent-1/configurations/default/harness",
        headers=HEADERS,
        json={
            "execution_mode": "code",
            "code": "_private = 1\noutput(_private)\n",
        },
    )
    assert bad_code_restricted.status_code == 422

    # Syntax error in code
    bad_code_syntax = await client.patch(
        "/api/v2/agent/agent-1/configurations/default/harness",
        headers=HEADERS,
        json={
            "execution_mode": "code",
            "code": "def broken(:\n    pass\n",
        },
    )
    assert bad_code_syntax.status_code == 422

    # Explicit blank model in loop mode
    bad_loop_model = await client.patch(
        "/api/v2/agent/agent-1/configurations/default/harness",
        headers=HEADERS,
        json={"execution_mode": "loop", "harness_config": {"model": "   "}},
    )
    assert bad_loop_model.status_code == 422


async def test_v2_prompts_and_sessions_and_procedural_endpoints(v2_test_env):
    client, app, manager, _ = v2_test_env

    # Prompts CRUD
    p_create = await client.post(
        "/api/v2/agent/agent-1/prompts",
        headers=HEADERS,
        json={
            "name": "summarize_ticket",
            "description": "Summarize support ticket",
            "prompt": "Ticket: {ticket_id}",
            "arguments": [{"name": "ticket_id", "description": "ID", "required": True}],
        },
    )
    assert p_create.status_code == 200
    prompt_id = p_create.json()["id"]

    p_get = await client.get(
        f"/api/v2/agent/agent-1/prompt/{prompt_id}", headers=HEADERS
    )
    assert p_get.status_code == 200
    assert p_get.json()["name"] == "summarize_ticket"

    p_patch = await client.patch(
        f"/api/v2/agent/agent-1/prompt/{prompt_id}",
        headers=HEADERS,
        json={
            "name": "summarize_ticket_v2",
            "description": "Updated",
            "prompt": "Ticket v2: {ticket_id}",
        },
    )
    assert p_patch.status_code == 200
    assert (
        await client.get(f"/api/v2/agent/agent-1/prompt/{prompt_id}", headers=HEADERS)
    ).json()["name"] == "summarize_ticket_v2"

    assert (
        await client.delete(
            f"/api/v2/agent/agent-1/prompt/{prompt_id}", headers=HEADERS
        )
    ).status_code == 200
    assert (
        await client.get(f"/api/v2/agent/agent-1/prompt/{prompt_id}", headers=HEADERS)
    ).status_code == 404

    # Sessions (NucliaDB-backed endpoints + 400 check when memory is absent)
    no_mem_resp = await client.get(
        "/api/v2/agent/agent-no-mem/sessions", headers=HEADERS
    )
    assert no_mem_resp.status_code == 400

    with (
        patch(
            "hyperforge.api.v2.session.create_session_resource",
            new_callable=AsyncMock,
            return_value=ResourceCreated(uuid="sess-uuid-1", seqid=1),
        ),
        patch(
            "hyperforge.api.v2.session.list_session_resources",
            new_callable=AsyncMock,
            return_value=ResourceList(
                resources=[],
                pagination={"page": 0, "size": 20, "last": True},
            ),
        ),
        patch(
            "hyperforge.api.v2.session.get_session_resource",
            new_callable=AsyncMock,
            return_value=Resource(id="sess-uuid-1", slug="s1", title="Session 1"),
        ),
        patch(
            "hyperforge.api.v2.session.update_session_resource",
            new_callable=AsyncMock,
        ),
        patch(
            "hyperforge.api.v2.session.delete_session_resource",
            new_callable=AsyncMock,
        ),
    ):
        s_post = await client.post(
            "/api/v2/agent/agent-1/sessions",
            headers=HEADERS,
            json={
                "slug": "s1",
                "name": "Session 1",
                "summary": "Summary",
                "data": "{}",
                "format": "JSON",
            },
        )
        assert s_post.status_code == 200
        assert s_post.json()["uuid"] == "sess-uuid-1"
        assert (
            await client.get("/api/v2/agent/agent-1/sessions", headers=HEADERS)
        ).status_code == 200
        assert (
            await client.get(
                "/api/v2/agent/agent-1/session/sess-uuid-1", headers=HEADERS
            )
        ).status_code == 200
        assert (
            await client.patch(
                "/api/v2/agent/agent-1/session/sess-uuid-1",
                headers=HEADERS,
                json={
                    "slug": "s1",
                    "name": "Session 1 Updated",
                    "summary": "Summary",
                    "data": "{}",
                    "format": "JSON",
                },
            )
        ).status_code == 200
        assert (
            await client.delete(
                "/api/v2/agent/agent-1/session/sess-uuid-1", headers=HEADERS
            )
        ).status_code == 200

    # Procedural Graph & Audit endpoints on `/api/v2/`
    pg_put = await client.put(
        "/api/v2/agent/agent-1/configurations/default/procedural-graph",
        headers=HEADERS,
        json={"skeleton": True, "promote": True, "comment": "v2 init"},
    )
    assert pg_put.status_code == 200
    v1_id = pg_put.json()["id"]

    pg_get = await client.get(
        "/api/v2/agent/agent-1/configurations/default/procedural-graph",
        headers=HEADERS,
    )
    assert pg_get.status_code == 200
    assert pg_get.json()["active_version_id"] == v1_id

    traj = AuditTrajectory(
        episode=AuditEpisode(
            id=str(uuid4()),
            account="acc-1",
            agent_id="agent-1",
            config_id="default",
            conversation_id="conv-1",
            turn_id="turn-1",
            execution_mode="loop",
            model="chatgpt-4.1",
            query="Test audit",
            final_output="Done",
            outcome_status="completed",
            total_steps=1,
        ),
        decisions=[
            AuditDecisionRecord(
                id=str(uuid4()),
                episode_id="unused",
                account="acc-1",
                agent_id="agent-1",
                config_id="default",
                step_index=0,
                decision_id="d1",
                decision_type="llm_action",
                active_node="Start",
                graph_scope="local",
                action_status="completed",
            )
        ],
    )
    traj.decisions[0].episode_id = traj.episode.id
    await manager.audit_store.start_episode(traj.episode)
    await manager.audit_store.record_decision(traj.decisions[0])

    reward_resp = await client.post(
        f"/api/v2/agent/agent-1/configurations/default/audit/episodes/{traj.episode.id}/reward",
        headers=HEADERS,
        json={"reward": 0.95, "source": "human"},
    )
    assert reward_resp.status_code == 200
    assert reward_resp.json()["episode"]["reward"] == 0.95

    export_resp = await client.get(
        "/api/v2/agent/agent-1/configurations/default/audit/export",
        headers=HEADERS,
    )
    assert export_resp.status_code == 200
    assert "llm_action" in export_resp.text


async def test_v2_interaction_ndjson_websocket_and_mcp_end_to_end():
    """Verify `/api/v2/` NDJSON POST, WebSocket, MCP (`tools` + `prompts`), and OAuth discovery."""
    import socket

    GLOBAL_REGISTRY.clear()
    load_entry_point_plugins()

    cfg = StandaloneConfig.validate_python(
        {
            "demo": {
                "title": "Demo v2 Agent",
                "system_prompt": "Answer concisely.",
                "prompts": [
                    PromptConfig(
                        name="greet",
                        description="Greeting prompt",
                        prompt="Say hello to {person}",
                    ).model_dump()
                ],
                "mcp": {
                    "tool_name": "default_code",
                    "description": "Deterministic static response",
                },
                "execution_mode": "code",
                "toolkits": [
                    {
                        "toolkit": "static",
                        "namespace": "docs",
                        "context": "Hyperforge v2 live!",
                    }
                ],
                "code": (
                    "res = docs__get_static_context()\n"
                    "txt = res['contexts'][0]['chunks'][0]['text']\n"
                    "output({'answer': txt, 'contexts': res['contexts']})\n"
                ),
            }
        }
    )
    settings = StandaloneSettings(
        agents_config=Path(os.devnull),
        external_nua_api_key=None,
    )
    app = StandaloneApplication(cfg, settings)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_cfg)
    if not uv_cfg.loaded:
        uv_cfg.load()
    server.lifespan = uv_cfg.lifespan_class(uv_cfg)
    await server.startup(sockets=None)

    try:
        base_http = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=base_http, timeout=20) as http:
            # 1) POST NDJSON interaction over `/api/v2/`
            async with http.stream(
                "POST",
                "/api/v2/agent/demo/session/ephemeral",
                json=InteractionRequest(question="Ping").model_dump(),
            ) as stream_resp:
                assert stream_resp.status_code == 200
                msgs = [
                    AragAnswer.model_validate_json(line)
                    async for line in stream_resp.aiter_lines()
                    if line.strip()
                ]
            assert any(m.answer == "Hyperforge v2 live!" for m in msgs)

            # 2) OAuth protected resource discovery over `/api/v2/`
            meta = await http.get(
                "/.well-known/oauth-protected-resource/api/v2/agent/demo/session/ephemeral/mcp"
            )
            assert meta.status_code == 200
            assert "/api/v2/agent/demo/session/ephemeral/mcp" in meta.json()["resource"]

        # 3) WebSocket interaction over `/api/v2/`
        ws_msgs: list[AragAnswer] = []
        async with connect(
            f"ws://127.0.0.1:{port}/api/v2/agent/demo/session/ephemeral/ws"
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "question": "Ping WS",
                        "operation": InteractionOperation.QUESTION,
                    }
                )
            )
            async for raw in ws:
                parsed = AragAnswer.model_validate_json(raw)
                ws_msgs.append(parsed)
                if parsed.operation in (AnswerOperation.DONE, AnswerOperation.ERROR):
                    break
        assert any(m.answer == "Hyperforge v2 live!" for m in ws_msgs)

        # 4) MCP streamable HTTP (`list_tools`, `call_tool`, `list_prompts`, `get_prompt`)
        mcp_url = f"{base_http}/api/v2/agent/demo/session/ephemeral/mcp"
        async with (
            streamable_http_client(mcp_url) as (read_stream, write_stream, _),
            ClientSession(read_stream, write_stream) as mcp_session,
        ):
            await mcp_session.initialize()
            tools = await mcp_session.list_tools()
            assert [t.name for t in tools.tools] == ["default_code"]

            tool_res = await mcp_session.call_tool("default_code", {"query": "Run"})
            assert not tool_res.isError
            assert any(
                getattr(c, "text", "") == "Hyperforge v2 live!"
                for c in tool_res.content
            )

            prompts = await mcp_session.list_prompts()
            assert [p.name for p in prompts.prompts] == ["greet"]
            prompt_res = await mcp_session.get_prompt("greet", {"person": "Ada"})
            assert "Say hello to Ada" in prompt_res.messages[0].content.text  # type: ignore[union-attr]
    finally:
        await server.shutdown()


async def test_v2_openapi_schema_extraction(tmp_path: Path, monkeypatch):
    import copy
    import sys

    from hyperforge import openapi

    out_file = tmp_path / "openapi_v2.json"
    monkeypatch.setattr(
        sys, "argv", ["hyperforge-extract-openapi", str(out_file), "2", "abc1234"]
    )
    openapi.extract_openapi_command("arag", "ARAG API", copy.deepcopy(v2.router))
    doc = json.loads(out_file.read_text())

    assert doc["info"]["version"] == "2.0.0"
    paths = set(doc["paths"].keys())
    assert {
        "/agent/{agent_id}/rules",
        "/agent/{agent_id}/drivers",
        "/agent/{agent_id}/skills",
        "/agent/{agent_id}/configurations",
        "/agent/{agent_id}/configurations/{config_id}",
        "/agent/{agent_id}/configurations/{config_id}/harness",
        "/agent/{agent_id}/configurations/{config_id}/toolkits",
        "/agent/{agent_id}/prompts",
        "/agent/{agent_id}/sessions",
        "/agent/{agent_id}/session/{session}",
        "/agent/{agent_id}/session/{session}/mcp",
        "/agent/{agent_id}/configurations/{config_id}/procedural-graph",
        "/agent/{agent_id}/configurations/{config_id}/audit/episodes",
    }.issubset(paths)
    assert "/agent/{agent_id}/configurations/{config_id}/session/{session}" not in paths
    assert any(
        parameter["name"] == "config_id" and parameter["in"] == "query"
        for parameter in doc["paths"]["/agent/{agent_id}/session/{session}"]["post"][
            "parameters"
        ]
    )
    assert not any("/workflow" in path for path in paths)
    assert "WorkflowData" not in doc["components"]["schemas"]
    assert "config_id" in {
        parameter["name"]
        for parameter in doc["paths"]["/agent/{agent_id}/configurations/{config_id}"][
            "get"
        ]["parameters"]
    }
    for removed in ("preprocess", "context", "generation", "postprocess"):
        assert (
            f"/agent/{{agent_id}}/configurations/{{config_id}}/{removed}" not in paths
        )


async def test_v2_code_validation_harness_memories_and_studio_telemetry(v2_test_env):
    """Verify v2 Studio endpoints: workflow code validation, Harness memories/events, and runtime session inspection."""
    client, _, _, _ = v2_test_env

    # 1) RestrictedPython & AST code validation
    valid_resp = await client.post(
        "/api/v2/configurations/validate-code",
        headers=HEADERS,
        json={
            "code": (
                "batches = parallel([call(kb__ask, question=question)])\n"
                "emit_step('Done', value='ok')\n"
                "output({'answer': 'ok', 'is_answered': True})\n"
            )
        },
    )
    assert valid_resp.status_code == 200
    vbody = valid_resp.json()
    assert vbody["valid"] is True
    assert vbody["uses_parallel"] is True
    assert vbody["uses_output"] is True
    assert vbody["uses_emit_step"] is True
    assert "kb__ask" in vbody["calls"]

    invalid_resp = await client.post(
        "/api/v2/configurations/validate-code",
        headers=HEADERS,
        json={"code": "import os\noutput({'answer': 'bad'})"},
    )
    assert invalid_resp.status_code == 200
    assert invalid_resp.json()["valid"] is False
    assert "import" in (invalid_resp.json()["error"] or "").lower()

    # 2) Harness long-term memory CRUD on PostgresHarnessStorage-backed v2 API
    mem_create = await client.post(
        "/api/v2/agent/agent-1/harness/memories",
        headers=HEADERS,
        json={
            "scope": "global",
            "text": "Fiscal year starts April 1.",
            "metadata": {"source": "studio"},
        },
    )
    assert mem_create.status_code == 200
    mem_id = mem_create.json()["id"]

    mem_list = await client.get(
        "/api/v2/agent/agent-1/harness/memories?scope=global&query=Fiscal",
        headers=HEADERS,
    )
    assert mem_list.status_code == 200
    assert [m["id"] for m in mem_list.json()] == [mem_id]

    assert (
        await client.delete(
            f"/api/v2/agent/agent-1/harness/memories/{mem_id}?scope=global",
            headers=HEADERS,
        )
    ).status_code == 200
    assert (
        await client.get("/api/v2/agent/agent-1/harness/memories", headers=HEADERS)
    ).json() == []

    # 3) Standalone named-session interaction populates runtime sessions, Harness events, and procedural graph
    GLOBAL_REGISTRY.clear()
    load_entry_point_plugins()
    standalone_cfg = StandaloneConfig.validate_python(
        {
            "studio-agent": {
                "title": "Studio Demo",
                "execution_mode": "code",
                "toolkits": [
                    {
                        "toolkit": "static",
                        "namespace": "docs",
                        "context": "Studio trace context chunk",
                    }
                ],
                "code": (
                    "res = docs__get_static_context()\n"
                    "output({'answer': '42 from studio', 'contexts': res['contexts'], 'is_answered': True})\n"
                ),
            }
        }
    )
    app = StandaloneApplication(
        standalone_cfg,
        StandaloneSettings(agents_config=Path(os.devnull), external_nua_api_key=None),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as sclient,
    ):
        # Serve built frontend SPA index.html at /
        index_resp = await sclient.get("/")
        assert index_resp.status_code == 200
        assert "Hyperforge v2 Studio" in index_resp.text

        # Initialize procedural graph skeleton via v2 endpoint on StandaloneApplication
        pg_init = await sclient.put(
            "/api/v2/agent/studio-agent/configurations/default/procedural-graph",
            json={"skeleton": True, "promote": True},
        )
        assert pg_init.status_code == 200

        # Run a named session turn
        async with sclient.stream(
            "POST",
            "/api/v2/agent/studio-agent/session/sess-studio-1",
            json={"question": "Test trace"},
        ) as run_resp:
            assert run_resp.status_code == 200
            _ = [line async for line in run_resp.aiter_lines() if line.strip()]

        # Inspect runtime session memory
        rt_resp = await sclient.get("/api/v2/agent/studio-agent/runtime/sessions")
        assert rt_resp.status_code == 200
        rt_sessions = rt_resp.json()
        assert len(rt_sessions) == 1
        assert rt_sessions[0]["session_id"] == "sess-studio-1"
        assert rt_sessions[0]["interactions"][0]["final_answer"] == "42 from studio"
        assert (
            rt_sessions[0]["interactions"][0]["contexts"][0]["chunks"][0]["text"]
            == "Studio trace context chunk"
        )

        # Inspect persisted Harness conversation & events
        convs = (
            await sclient.get("/api/v2/agent/studio-agent/harness/conversations")
        ).json()
        assert [c["id"] for c in convs] == ["sess-studio-1"]
        events = (
            await sclient.get(
                "/api/v2/agent/studio-agent/harness/conversations/sess-studio-1/events"
            )
        ).json()
        assert any(ev["type"] == "turn.completed" for ev in events)

        # Inspect recorded audit episode
        episodes = (
            await sclient.get(
                "/api/v2/agent/studio-agent/configurations/default/audit/episodes"
            )
        ).json()
        assert len(episodes) >= 1
        assert episodes[0]["episode"]["query"] == "Test trace"
