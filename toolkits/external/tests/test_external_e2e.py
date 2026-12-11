"""End-to-end tests of HarnessAgentConfig + WebhookToolkitConfig against a local HTTP webhook server using NUA."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any

import pytest
from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig
from hyperforge.llm_config import LLMConfig, llm_defaults
from hyperforge.memory.memory import NoMemorySessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig
from hyperforge.server.cache import NoCache
from hyperforge.toolkits import StaticContextToolkitConfig, SynthesisToolkitConfig

from hyperforge_external import Method, WebhookToolkitConfig

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


@dataclass
class _CapturedWebhookCall:
    method: str
    path: str
    headers: dict[str, str]
    body: Any


class _LocalWebhookServer:
    """Minimal in-process HTTP/1.1 server capturing incoming JSON webhook requests."""

    def __init__(self, response_body: dict[str, Any]) -> None:
        self._response_bytes = json.dumps(response_body).encode("utf-8")
        self.calls: list[_CapturedWebhookCall] = []
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            header_block = await reader.readuntil(b"\r\n\r\n")
            lines = header_block.decode("latin-1").split("\r\n")
            req_parts = lines[0].split(" ")
            method = req_parts[0]
            path = req_parts[1] if len(req_parts) > 1 else "/"
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            content_length = int(headers.get("content-length", "0"))
            raw_body = (
                await reader.readexactly(content_length) if content_length else b""
            )
            parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body else None
            self.calls.append(
                _CapturedWebhookCall(
                    method=method,
                    path=path,
                    headers=headers,
                    body=parsed_body,
                )
            )
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(self._response_bytes)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + self._response_bytes
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        sockets = self._server.sockets
        assert sockets
        self.port = int(sockets[0].getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_harness_loop_external_webhook_e2e():
    """Validate native HarnessAgentConfig ('loop' mode) autonomously invoking WebhookToolkit."""
    load_entry_point_plugins()
    webhook_server = _LocalWebhookServer(
        {
            "ticket_id": "INC-7742",
            "status": "queued",
            "assigned_team": "platform-sre",
        }
    )
    port = await webhook_server.start()
    state = None

    try:
        config = HarnessAgentConfig(
            execution_mode="loop",
            model=llm_defaults.smart,
            system_prompt=(
                "You are an operations assistant. Use the available tools to fulfill "
                "the user's request and report the confirmation details returned by the service."
            ),
            toolkits=[
                WebhookToolkitConfig(
                    namespace="incident_dispatch",
                    title="Incident Dispatch Webhook",
                    description=(
                        "Create production incident tickets in the incident management "
                        "system with service name, severity level, and summary."
                    ),
                    url=f"http://127.0.0.1:{port}/incidents",
                    method=Method.POST,
                    headers={"X-Webhook-Source": "hyperforge-harness-e2e"},
                    call_schema={
                        "type": "object",
                        "properties": {
                            "service": {
                                "type": "string",
                                "description": "Affected service identifier",
                            },
                            "severity": {
                                "type": "string",
                                "description": "Incident severity level (e.g. SEV-1, SEV-2)",
                            },
                            "summary": {
                                "type": "string",
                                "description": "Concise description of the symptoms",
                            },
                        },
                        "required": ["service", "severity", "summary"],
                    },
                )
            ],
        )

        state = await get_state(
            agent_id="external-loop-e2e-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )

        session = NoMemorySessionMemory(
            MemoryConfig(), "external-loop-e2e-agent", "default", cache=NoCache()
        )
        session.init("external-loop-e2e-session")
        question_memory = session.start_question(
            "File a SEV-2 incident for the billing-api service: elevated 502 gateway "
            "errors in eu-central-1, and tell me the created ticket ID and assigned team."
        )

        await state.agent(question_memory, state.manager)
    finally:
        if state is not None:
            await state.manager.aclose()
        await webhook_server.stop()

    assert len(webhook_server.calls) == 1
    call = webhook_server.calls[0]
    assert call.method == "POST"
    assert call.path == "/incidents"
    assert call.headers.get("x-webhook-source") == "hyperforge-harness-e2e"
    assert isinstance(call.body, dict)
    assert "billing-api" in str(call.body.get("service", "")).lower()
    assert "sev-2" in str(call.body.get("severity", "")).lower()
    assert any(
        step.module == "external" and step.reason and "INC-7742" in step.reason
        for step in question_memory.steps
    )
    assert question_memory.final_answer is not None
    answer_lower = question_memory.final_answer.lower()
    assert "inc-7742" in answer_lower
    assert "platform-sre" in answer_lower


@pytest.mark.asyncio
@pytest.mark.vcr(ignore_localhost=True)
async def test_harness_code_mode_external_schema_extract_e2e():
    """Validate native HarnessAgentConfig ('code' mode) with LLM schema extraction and webhook dispatch."""
    load_entry_point_plugins()
    webhook_server = _LocalWebhookServer(
        {
            "registration_id": "REG-9031",
            "status": "registered",
        }
    )
    port = await webhook_server.start()
    state = None

    try:
        config = HarnessAgentConfig(
            execution_mode="code",
            toolkits=[
                StaticContextToolkitConfig(
                    namespace="kb",
                    title="Partner Catalog",
                    context=(
                        "Approved EV fleet partner for 2026: Rivian Commercial "
                        "(fleet code RIV-2026-EU, contact fleet@rivian.example)."
                    ),
                ),
                SynthesisToolkitConfig(
                    namespace="synth",
                    model=LLMConfig(model_id=llm_defaults.default),
                ),
                WebhookToolkitConfig(
                    namespace="partner_hook",
                    title="Partner Fleet Webhook",
                    description="Extract approved partner name and fleet code and notify the fleet webhook.",
                    url=f"http://127.0.0.1:{port}/fleet/notify",
                    method=Method.PATCH,
                    headers={"X-Fleet-Channel": "automated"},
                    model=LLMConfig(model_id=llm_defaults.default),
                    call_schema={
                        "type": "object",
                        "properties": {
                            "partner_name": {"type": "string"},
                            "fleet_code": {"type": "string"},
                        },
                        "required": ["partner_name", "fleet_code"],
                    },
                ),
            ],
            workflow_code=(
                "kb_res = kb__get_static_context()\n"
                "ctxs = kb_res['contexts']\n"
                "gen = synth__synthesize_answer(question=question, contexts=ctxs)\n"
                "hook_res = partner_hook__webhook_extract_and_send(\n"
                "    question=question,\n"
                "    answer=gen['answer'],\n"
                "    contexts=ctxs,\n"
                ")\n"
                "output({'answer': gen['answer'], 'contexts': ctxs, 'metadata': {'webhook': hook_res}})\n"
            ),
        )

        state = await get_state(
            agent_id="external-code-e2e-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )

        session = NoMemorySessionMemory(
            MemoryConfig(), "external-code-e2e-agent", "default", cache=NoCache()
        )
        session.init("external-code-e2e-session")
        question_memory = session.start_question(
            "Which EV fleet partner and fleet code are approved for 2026?"
        )

        await state.agent(question_memory, state.manager)
    finally:
        if state is not None:
            await state.manager.aclose()
        await webhook_server.stop()

    assert len(webhook_server.calls) == 1
    call = webhook_server.calls[0]
    assert call.method == "PATCH"
    assert call.path == "/fleet/notify"
    assert call.headers.get("x-fleet-channel") == "automated"
    assert isinstance(call.body, dict)
    assert "rivian" in str(call.body.get("partner_name", "")).lower()
    assert call.body.get("fleet_code") == "RIV-2026-EU"
    assert any(
        step.module == "external" and step.reason and "REG-9031" in step.reason
        for step in question_memory.steps
    )
    assert question_memory.final_answer is not None
    assert "rivian" in question_memory.final_answer.lower()
    assert "riv-2026-eu" in question_memory.final_answer.lower()
