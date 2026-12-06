"""Example: Running Hyperforge AgentHarness against a local OpenAI-compatible API.

Works with Ollama (`http://localhost:11434/v1`), vLLM (`http://localhost:8000/v1`),
LM Studio (`http://localhost:1234/v1`), or llama.cpp.

Usage against a running local server (e.g. Ollama):
    OPENAI_BASE_URL="http://localhost:11434/v1" \\
    OPENAI_MODEL="qwen3:8b" \\
    uv run python example_local_openai_harness.py

Self-contained demo (starts a local mock OpenAI SSE server + status HTTP server):
    uv run python example_local_openai_harness.py --self-test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from typing import Any, Literal

from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig
from hyperforge.harness_sdk import (
    AgentHarness,
    BaseToolkit,
    HarnessEventType,
    HarnessSkill,
    HarnessTool,
    NucliaModelClient,
    OpenAIChatCompletionsClient,
    ToolCallContext,
    ToolkitConfig,
    ToolkitRuntime,
    assemble_toolkits,
    tool,
)
from hyperforge.manager import Manager
from hyperforge.memory.memory import EphemeralSessionMemory
from hyperforge.models import ExternalUsage, ExternalUsageOperation, MemoryConfig, Rules
from hyperforge.toolkits import StaticContextToolkit, StaticContextToolkitConfig
from hyperforge_http import HTTPToolkit, HTTPToolkitConfig
from pydantic import BaseModel, Field

# ============================================================================
# 1. Custom Toolkit Example (`BaseToolkit` + `@tool` + `HarnessSkill`)
# ============================================================================


class ServiceSLOInput(BaseModel):
    service: str = Field(
        description="Service name, e.g. 'payments-api' or 'search-api'."
    )


class ServiceSLOOutput(BaseModel):
    service: str
    availability_target: str
    p99_latency_ms: int
    oncall_channel: str


class CapacityInput(BaseModel):
    peak_rps: float = Field(gt=0, description="Expected peak requests per second.")
    rps_per_replica: float = Field(
        default=120.0, gt=0, description="Sustained RPS handled by a single replica."
    )
    headroom_ratio: float = Field(
        default=1.3, ge=1.0, description="Safety headroom multiplier (e.g. 1.3 = +30%)."
    )


class CapacityOutput(BaseModel):
    recommended_replicas: int
    effective_target_rps: float


class OpsToolkitConfig(ToolkitConfig):
    toolkit: Literal["ops_demo"] = "ops_demo"
    environment: str = "production"


class OpsToolkit(BaseToolkit[OpsToolkitConfig]):
    """Example custom toolkit bundling typed tools, skills, and usage reporting."""

    toolkit_id = "ops_demo"

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        SLO_CATALOG: dict[str, tuple[str, int, str]] = {
            "payments-api": ("99.95%", 180, "#oncall-payments"),
            "search-api": ("99.90%", 250, "#oncall-search"),
        }

        @tool(
            name="lookup_service_slo",
            description="Look up availability target, latency SLO, and on-call channel for a service.",
        )
        async def lookup_service_slo(
            call_context: ToolCallContext, value: ServiceSLOInput
        ) -> ServiceSLOOutput:
            # Optional: record external/provider usage so `harness.usage` aggregates it
            call_context.record_usage(
                external_usage=[
                    ExternalUsage(
                        operation=ExternalUsageOperation.INTERNET_SEARCH,
                        provider="internal-slo-catalog",
                        model=self.config.environment,
                        requests=1,
                    )
                ]
            )
            key = value.service.strip().lower()
            avail, p99, chan = SLO_CATALOG.get(key, ("99.50%", 500, "#oncall-platform"))
            return ServiceSLOOutput(
                service=key,
                availability_target=avail,
                p99_latency_ms=p99,
                oncall_channel=chan,
            )

        @tool(
            name="calculate_replicas",
            description="Calculate recommended replica count for a target peak RPS with safety headroom.",
        )
        async def calculate_replicas(
            _call_context: ToolCallContext, value: CapacityInput
        ) -> CapacityOutput:
            import math

            effective = round(value.peak_rps * value.headroom_ratio, 2)
            replicas = max(2, math.ceil(effective / value.rps_per_replica))
            return CapacityOutput(
                recommended_replicas=replicas,
                effective_target_rps=effective,
            )

        return [lookup_service_slo, calculate_replicas]

    async def build_skills(self) -> Sequence[HarnessSkill]:
        return [
            HarnessSkill(
                id="capacity_planning_guide",
                name="Service SLO & Capacity Planning Playbook",
                description="How to check service SLOs and size replica counts for traffic spikes.",
                instructions=(
                    "1. Call `{namespace_prefix}lookup_service_slo` to check the service's tier and on-call.\n"
                    "2. Call `{namespace_prefix}calculate_replicas` to compute replicas with headroom.\n"
                    "3. Summarize both the SLO targets and the replica recommendation clearly."
                ),
                recommended_tools=("lookup_service_slo", "calculate_replicas"),
            )
        ]


# ============================================================================
# 2. Pattern A: Direct `AgentHarness` SDK + Basic & Custom Toolkits
# ============================================================================


async def run_direct_harness_example(
    *,
    base_url: str,
    api_key: str,
    model: str,
    status_endpoint_url: str | None = None,
) -> None:
    print(
        f"\n=== Pattern A: Direct AgentHarness against {base_url} (model={model}) ==="
    )

    # Assemble built-in toolkits + our custom OpsToolkit
    toolkits: list[BaseToolkit[Any]] = [
        StaticContextToolkit(
            StaticContextToolkitConfig(
                namespace="runbook",
                title="Traffic Event Runbook",
                context=(
                    "Black Friday policy: payments-api expects 950 peak RPS, handles 120 RPS "
                    "per replica, and requires a 1.35 headroom ratio."
                ),
            )
        ),
        OpsToolkit(OpsToolkitConfig(namespace="ops", environment="production")),
    ]
    if status_endpoint_url:
        toolkits.append(
            HTTPToolkit(
                HTTPToolkitConfig(
                    namespace="cluster_status",
                    title="Live Cluster Status API",
                    url=status_endpoint_url,
                    method="GET",
                    question_query_param="service",
                )
            )
        )

    manager = Manager(allow_private_network_endpoints=True)
    tools, skills = await assemble_toolkits(
        toolkits,
        runtime=ToolkitRuntime(execution_context={"manager": manager}),
    )

    # Connect to any OpenAI-compatible `/v1/chat/completions` endpoint
    openai_transport = OpenAIChatCompletionsClient(
        base_url=base_url,
        api_key=api_key,
    )
    model_client = NucliaModelClient(
        openai_transport,
        reasoning_effort=None,  # Set to "low"/"medium"/"high" if your local server supports it
        max_tokens=2048,
        temperature=0.1,
    )

    harness = AgentHarness(
        model=model,
        model_client=model_client,
        tools=tools,
        skills=skills,
        system_prompt=(
            "You are a reliability engineering assistant. Check the runbook, service SLO, "
            "and capacity calculator tools before answering."
        ),
        execution_context={"manager": manager},
    )

    prompt = (
        "Prepare a Black Friday readiness summary for payments-api: check the runbook "
        "policy, look up its SLO, and compute the recommended replica count."
    )
    try:
        async with harness:
            async for event in harness.run(prompt):
                if event.type == HarnessEventType.TOOL_REQUESTED:
                    call = event.payload["call"]
                    print(f"  [tool ->] {call['name']}({call['arguments']})")
                elif event.type == HarnessEventType.TEXT_DELTA:
                    print(event.payload["text"], end="", flush=True)
                elif event.type == HarnessEventType.TURN_COMPLETED:
                    print("\n\nAggregated Harness Usage:")
                    print(json.dumps(event.payload["usage"], indent=2))
    finally:
        await model_client.aclose()


# ============================================================================
# 3. Pattern B: Declarative `HarnessAgentConfig` via `get_state(local_openai=...)`
# ============================================================================


async def run_declarative_config_example(
    *,
    base_url: str,
    api_key: str,
    model: str,
    status_endpoint_url: str,
) -> None:
    print(
        f"\n=== Pattern B: HarnessAgentConfig via get_state(local_openai={base_url!r}) ==="
    )
    load_entry_point_plugins()

    config = HarnessAgentConfig(
        execution_mode="loop",
        model=model,
        reasoning_effort=None,
        system_prompt=(
            "You are an infrastructure assistant. Fetch live cluster status via the "
            "HTTP tool and combine it with the static runbook context."
        ),
        toolkits=[
            StaticContextToolkitConfig(
                namespace="runbook",
                title="Maintenance Policy",
                context="Zero-downtime deploys require at least 2 healthy zones.",
            ),
            HTTPToolkitConfig(
                namespace="status_api",
                title="Live Cluster Health Endpoint",
                url=status_endpoint_url,
                method="GET",
                question_query_param="service",
            ),
        ],
    )

    state = await get_state(
        agent_id="local-openai-demo",
        config=config,
        local_openai=base_url,
        local_openai_model=model,
        external_nua_api_key=api_key,
        allow_private_network_endpoints=True,
    )
    try:
        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="local-openai-demo",
            workflow_id="default",
            rules=Rules(),
        )
        session.init("demo-session")
        memory = session.start_question(
            "Is payments-api healthy enough for a zero-downtime deploy right now?"
        )

        await state.agent(memory, state.manager)
        print(f"Final Answer:\n{memory.final_answer}")
        print(f"QuestionMemory Usage:\n{json.dumps(memory.usage, indent=2)}")
    finally:
        await state.manager.aclose()


# ============================================================================
# 4. Self-Test Mock Servers (`--self-test` requires no external daemon)
# ============================================================================


async def _start_mock_local_servers() -> tuple[asyncio.AbstractServer, str, str]:
    """Spin up a tiny in-process OpenAI SSE server + HTTP status endpoint on 127.0.0.1."""

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            header_block = await reader.readuntil(b"\r\n\r\n")
            lines = header_block.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(length) if length else b""

            if method == "GET" and path.startswith("/cluster-status"):
                body = json.dumps(
                    {
                        "service": "payments-api",
                        "healthy_zones": ["eu-west-1a", "eu-west-1b", "eu-west-1c"],
                        "current_replicas": 6,
                    }
                ).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            req = json.loads(raw_body.decode("utf-8"))
            messages = req.get("messages", [])
            tool_names = {
                t["function"]["name"]
                for t in (req.get("tools") or [])
                if "function" in t
            }
            called_tools = {
                tc["function"]["name"]
                for m in messages
                if m.get("role") == "assistant"
                for tc in (m.get("tool_calls") or [])
            }

            chunks: list[dict[str, Any]] = []
            if "ops__lookup_service_slo" in tool_names and not called_tools:
                chunks.append(
                    {
                        "id": "chatcmpl-local-1",
                        "object": "chat.completion.chunk",
                        "model": req["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_runbook",
                                            "type": "function",
                                            "function": {
                                                "name": "runbook__get_static_context",
                                                "arguments": "{}",
                                            },
                                        },
                                        {
                                            "index": 1,
                                            "id": "call_slo",
                                            "type": "function",
                                            "function": {
                                                "name": "ops__lookup_service_slo",
                                                "arguments": json.dumps(
                                                    {"service": "payments-api"}
                                                ),
                                            },
                                        },
                                        {
                                            "index": 2,
                                            "id": "call_cap",
                                            "type": "function",
                                            "function": {
                                                "name": "ops__calculate_replicas",
                                                "arguments": json.dumps(
                                                    {
                                                        "peak_rps": 950,
                                                        "rps_per_replica": 120,
                                                        "headroom_ratio": 1.35,
                                                    }
                                                ),
                                            },
                                        },
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 180,
                            "completion_tokens": 45,
                            "total_tokens": 225,
                        },
                    }
                )
            elif "status_api__http_fetch" in tool_names and not called_tools:
                chunks.append(
                    {
                        "id": "chatcmpl-local-2",
                        "object": "chat.completion.chunk",
                        "model": req["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_rb2",
                                            "type": "function",
                                            "function": {
                                                "name": "runbook__get_static_context",
                                                "arguments": "{}",
                                            },
                                        },
                                        {
                                            "index": 1,
                                            "id": "call_http",
                                            "type": "function",
                                            "function": {
                                                "name": "status_api__http_fetch",
                                                "arguments": json.dumps(
                                                    {"question": "payments-api"}
                                                ),
                                            },
                                        },
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 140,
                            "completion_tokens": 30,
                            "total_tokens": 170,
                        },
                    }
                )
            else:
                text = (
                    "Readiness summary for payments-api: SLO is 99.95% (p99 <= 180ms, "
                    "#oncall-payments). For 950 peak RPS with 1.35x headroom (1282.5 RPS), "
                    "scale to 11 replicas. Cluster currently has 3 healthy zones, satisfying "
                    "the >= 2 zone policy."
                )
                chunks.append(
                    {
                        "id": "chatcmpl-local-final",
                        "object": "chat.completion.chunk",
                        "model": req["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 260,
                            "completion_tokens": 52,
                            "total_tokens": 312,
                        },
                    }
                )

            sse_lines = (
                "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
                + "data: [DONE]\n\n"
            )
            sse_bytes = sse_lines.encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + f"Content-Length: {len(sse_bytes)}\r\nConnection: close\r\n\r\n".encode()
                + sse_bytes
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    assert server.sockets
    port = int(server.sockets[0].getsockname()[1])
    return (
        server,
        f"http://127.0.0.1:{port}/v1",
        f"http://127.0.0.1:{port}/cluster-status",
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
        help="OpenAI-compatible base URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "local-dev-key"),
        help="API key sent as Bearer token (default: local-dev-key)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "qwen3:8b"),
        help="Model identifier served by the local endpoint (default: qwen3:8b)",
    )
    parser.add_argument(
        "--status-url",
        default=os.environ.get("STATUS_ENDPOINT_URL"),
        help="Optional live HTTP GET URL to attach as an HTTPToolkit in Pattern A & B.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Start an in-process mock OpenAI SSE server + HTTP status endpoint to verify end-to-end.",
    )
    args = parser.parse_args()

    mock_server: asyncio.AbstractServer | None = None
    base_url: str = args.base_url
    status_url: str | None = args.status_url

    try:
        if args.self_test:
            mock_server, base_url, status_url = await _start_mock_local_servers()

        await run_direct_harness_example(
            base_url=base_url,
            api_key=args.api_key,
            model=args.model,
            status_endpoint_url=status_url,
        )

        if status_url is not None:
            await run_declarative_config_example(
                base_url=base_url,
                api_key=args.api_key,
                model=args.model,
                status_endpoint_url=status_url,
            )
    finally:
        if mock_server is not None:
            mock_server.close()
            await mock_server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
