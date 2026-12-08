"""End-to-end and unit tests for HTTPToolkit configured with HarnessAgentConfig."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from hyperforge.configure import load_entry_point_plugins
from hyperforge.engine import get_state
from hyperforge.harness import HarnessAgentConfig
from hyperforge.harness_sdk import ToolCallContext
from hyperforge.interaction import AragAnswer
from hyperforge.llm_config import LLMConfig, llm_defaults
from hyperforge.manager import Manager
from hyperforge.memory.memory import EphemeralSessionMemory, NoMemorySessionMemory
from hyperforge.minimal_fixtures import cassette_nua_key
from hyperforge.models import MemoryConfig, Rule, Rules
from hyperforge.server.cache import NoCache
from hyperforge.toolkits import SynthesisToolkitConfig
from hyperforge.utils.http import PrivateUrlError, ResponseTooLargeError

from hyperforge_http import HTTPToolkit, HTTPToolkitConfig

NUA_KEY = os.environ.get(
    "NUA_KEY",
) or cassette_nua_key("https://europe-1.dp.progress.cloud/")


@dataclass
class _CapturedHTTPRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: str


class _LocalHTTPContextServer:
    """In-process HTTP/1.1 test server recording incoming GET/POST requests."""

    def __init__(self, response_text: str, *, status_code: int = 200) -> None:
        self._response_bytes = response_text.encode("utf-8")
        self._status_code = status_code
        self.requests: list[_CapturedHTTPRequest] = []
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
            raw_target = req_parts[1] if len(req_parts) > 1 else "/"
            split_target = urlsplit(raw_target)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            content_length = int(headers.get("content-length", "0"))
            raw_body = (
                await reader.readexactly(content_length) if content_length else b""
            )
            self.requests.append(
                _CapturedHTTPRequest(
                    method=method,
                    path=split_target.path,
                    query=parse_qs(split_target.query),
                    headers=headers,
                    body=raw_body.decode("utf-8", errors="replace"),
                )
            )
            reason = "OK" if self._status_code == 200 else "Error"
            writer.write(
                f"HTTP/1.1 {self._status_code} {reason}\r\n".encode("ascii")
                + b"Content-Type: text/plain; charset=utf-8\r\n"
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


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_http_static_get():
    """Validate HarnessAgentConfig ('loop' mode) retrieving GET context via HTTPToolkitConfig."""
    load_entry_point_plugins()
    answers: list[AragAnswer] = []
    server = _LocalHTTPContextServer(
        "Experts from the University of Nuclia have found that waking up relaxed "
        "can be achieved by following a consistent sleep schedule, creating a calming "
        "bedtime routine, and ensuring a comfortable sleep environment. Also, if your "
        "alarm is a BetterStack call, it will help you clear your mind."
    )
    port = await server.start()
    state = None

    async def callback(obj: AragAnswer) -> None:
        answers.append(obj)

    try:
        config = HarnessAgentConfig(
            execution_mode="loop",
            model=llm_defaults.smart,
            system_prompt=(
                "You are a helpful wellness research assistant. Always fetch the "
                "relevant study notes from the available HTTP knowledge endpoint "
                "before answering the user's question."
            ),
            rules=Rules(rules=[Rule(prompt="Be polite")]),
            toolkits=[
                HTTPToolkitConfig(
                    namespace="sleep_kb",
                    title="University of Nuclia Sleep Study Endpoint",
                    url=f"http://127.0.0.1:{port}/context",
                    method="GET",
                    question_query_param="q",
                    headers={"X-Client-Suite": "hyperforge-http-e2e"},
                )
            ],
        )

        state = await get_state(
            agent_id="http-loop-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )
        session = EphemeralSessionMemory.from_config(
            config=MemoryConfig(),
            agent_id="http-loop-agent",
            workflow_id="default",
            rules=config.rules,
        )
        session.init("http-loop-session")
        question_memory = session.start_question(
            "According to the University of Nuclia study, what is the best way to wake up relaxed and what alarm do they mention?"
        )
        question_memory.set_callback_fn(callback)

        await state.agent(question_memory, state.manager)
    finally:
        if state is not None:
            await state.manager.aclose()
        await server.stop()

    assert len(server.requests) >= 1
    req = server.requests[0]
    assert req.method == "GET"
    assert req.path == "/context"
    assert req.headers.get("x-client-suite") == "hyperforge-http-e2e"
    assert "q" in req.query and req.query["q"][0]
    assert len(question_memory.contexts) == 1
    assert "BetterStack" in question_memory.contexts[0].chunks[0].text
    assert question_memory.final_answer is not None
    assert "BetterStack" in question_memory.final_answer
    assert any(
        ans.possible_answer is not None or ans.step is not None for ans in answers
    )
    assert question_memory.usage is not None
    assert question_memory.usage["input_tokens"] > 0


@pytest.mark.vcr(ignore_localhost=True)
@pytest.mark.asyncio
async def test_http_post_code_mode_harness_workflow():
    """Validate HarnessAgentConfig ('code' mode) executing POST form fetch + synthesis."""
    load_entry_point_plugins()
    server = _LocalHTTPContextServer(
        " Solaris-9 cluster maintenance window: Sundays 02:00-04:00 UTC, coordinator Priya Nair."
    )
    port = await server.start()
    state = None

    try:
        config = HarnessAgentConfig(
            execution_mode="code",
            toolkits=[
                HTTPToolkitConfig(
                    namespace="ops_http",
                    title="Cluster Maintenance API",
                    url=f"http://127.0.0.1:{port}/ops/window",
                    method="POST",
                    question_post_field="query",
                    headers={"X-Ops-Token": "ops-test"},
                ),
                SynthesisToolkitConfig(
                    namespace="synth",
                    model=LLMConfig(model_id=llm_defaults.default),
                ),
            ],
            workflow_code=(
                "fetched = ops_http__http_fetch(question=question)\n"
                "ctxs = fetched['contexts']\n"
                "gen = synth__synthesize_answer(question=question, contexts=ctxs)\n"
                "output({'answer': gen['answer'], 'contexts': ctxs})\n"
            ),
        )

        state = await get_state(
            agent_id="http-code-agent",
            config=config,
            external_nua_api_key=NUA_KEY,
            allow_private_network_endpoints=True,
        )
        session = NoMemorySessionMemory(
            MemoryConfig(), "http-code-agent", "default", cache=NoCache()
        )
        session.init("http-code-session")
        question_memory = session.start_question(
            "When is the Solaris-9 cluster maintenance window and who coordinates it?"
        )

        await state.agent(question_memory, state.manager)
    finally:
        if state is not None:
            await state.manager.aclose()
        await server.stop()

    assert len(server.requests) == 1
    req = server.requests[0]
    assert req.method == "POST"
    assert req.path == "/ops/window"
    assert req.headers.get("x-ops-token") == "ops-test"
    assert "query=" in req.body
    assert len(question_memory.contexts) == 1
    assert question_memory.final_answer is not None
    assert "02:00" in question_memory.final_answer
    assert "priya nair" in question_memory.final_answer.lower()
    assert question_memory.usage is not None
    assert question_memory.usage["nuclia_input_tokens"] > 0


@pytest.mark.asyncio
async def test_http_toolkit_enforces_ssrf_status_and_size_limits():
    """Verify SSRF protection by default, non-200 error handling, and max_response_bytes."""
    server = _LocalHTTPContextServer("A" * 512, status_code=200)
    port = await server.start()
    err_server = _LocalHTTPContextServer("upstream error", status_code=503)
    err_port = await err_server.start()

    try:
        tk = await HTTPToolkit.from_config(
            HTTPToolkitConfig(
                url=f"http://127.0.0.1:{port}/data",
                max_response_bytes=128,
            )
        )
        fetch_tool = (await tk.get_tools())[0]

        # 1. Private IP blocked when allow_private_network_endpoints is False (default)
        default_harness = SimpleNamespace(execution_context={})
        with pytest.raises(PrivateUrlError):
            await fetch_tool.execute(
                ToolCallContext(
                    harness=default_harness,  # type: ignore[arg-type]
                    name="http_fetch",
                    id="c-ssrf",
                ),
                {"question": "test"},
            )

        # 2. Non-Manager object in execution_context cannot bypass SSRF protection
        non_manager_harness = SimpleNamespace(
            execution_context={
                "manager": SimpleNamespace(allow_private_network_endpoints=True)
            }
        )
        with pytest.raises(PrivateUrlError):
            await fetch_tool.execute(
                ToolCallContext(
                    harness=non_manager_harness,  # type: ignore[arg-type]
                    name="http_fetch",
                    id="c-fake-mgr",
                ),
                {"question": "test"},
            )

        # 3. Response exceeding max_response_bytes raises ResponseTooLargeError
        private_ok_harness = SimpleNamespace(
            execution_context={"manager": Manager(allow_private_network_endpoints=True)}
        )
        with pytest.raises(ResponseTooLargeError):
            await fetch_tool.execute(
                ToolCallContext(
                    harness=private_ok_harness,  # type: ignore[arg-type]
                    name="http_fetch",
                    id="c-size",
                ),
                {"question": "test"},
            )

        # 4. Non-200 status raises RuntimeError
        err_tk = await HTTPToolkit.from_config(
            HTTPToolkitConfig(url=f"http://127.0.0.1:{err_port}/fail")
        )
        err_tool = (await err_tk.get_tools())[0]
        with pytest.raises(RuntimeError, match="status 503"):
            await err_tool.execute(
                ToolCallContext(
                    harness=private_ok_harness,  # type: ignore[arg-type]
                    name="http_fetch",
                    id="c-503",
                ),
                {"question": "test"},
            )
    finally:
        await server.stop()
        await err_server.stop()
