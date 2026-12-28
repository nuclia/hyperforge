import asyncio
import inspect
import logging
import sys
import tempfile
import tracemalloc
from collections.abc import AsyncIterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable

import pytest
from pydantic import BaseModel, Field, RootModel, field_serializer

from hyperforge.codemode import RestrictedPythonTask, WorkerExecutionRequest
from hyperforge.codemode import sandbox as sandbox_module
from hyperforge.codemode import worker as worker_module
from hyperforge.codemode.worker import guarded_module_attribute, redacted_error
from hyperforge.harness_sdk import (
    AgentHarness,
    CodeModeDispatch,
    CodeModeExecutionLimiter,
    CodemodeInput,
    CodeModeLimits,
    HarnessContextReference,
    HarnessContextType,
    HarnessEventType,
    HarnessTool,
    HarnessToolCall,
    ModelDelta,
    ToolCallContext,
    UsageLimits,
    codemode,
    create_codemode_tool,
    tool,
)
from hyperforge.harness_sdk.tools import codemode as codemode_module


def _ctx(harness: Any) -> ToolCallContext:
    return ToolCallContext(harness=harness, name="test")


class UpperInput(BaseModel):
    value: str


class UpperOutput(BaseModel):
    value: str


class SensitiveOutput(BaseModel):
    value: str
    secret: str


@tool(description="Uppercase a value")
async def upper(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
    return UpperOutput(value=input_value.value.upper())


@tool(
    description="Look up a public value",
    context_factory=lambda output: HarnessContextReference(
        type=HarnessContextType.STRUCTURED,
        content={"value": output.value},
    ),
)
async def lookup(_: ToolCallContext, input_value: UpperInput) -> SensitiveOutput:
    return SensitiveOutput(value=input_value.value.upper(), secret="internal")


class UnusedModel:
    async def stream(self, **kwargs) -> AsyncIterator[ModelDelta]:
        del kwargs
        yield ModelDelta(text="unused")


class RecordingRunner:
    def __init__(self, tasks: list[RestrictedPythonTask]) -> None:
        self.tasks = tasks
        self.requests: list[WorkerExecutionRequest] = []
        self.results: list[tuple[str, Any]] = []

    async def run(
        self, request: WorkerExecutionRequest, dispatch: CodeModeDispatch
    ) -> None:
        self.requests.append(request)
        for task in self.tasks:
            self.results.append((task.function, await dispatch(task)))


class CatchingRunner:
    def __init__(self, tasks: list[RestrictedPythonTask]) -> None:
        self.tasks = tasks
        self.errors: list[str] = []
        self.results: list[tuple[str, Any]] = []

    async def run(
        self, _request: WorkerExecutionRequest, dispatch: CodeModeDispatch
    ) -> None:
        for task in self.tasks:
            try:
                result = await dispatch(task)
            except Exception as exc:
                self.errors.append(str(exc))
            else:
                self.results.append((task.function, result))


def worker_task(function: str, *args: Any, **kwargs: Any) -> RestrictedPythonTask:
    return RestrictedPythonTask(
        function=function,
        agent="harness",
        args=args,
        keyword_args=kwargs,
    )


def local_codemode(
    *capabilities: Callable[..., Any],
    limits: CodeModeLimits | None = None,
    execution_limiter: CodeModeExecutionLimiter | None = None,
) -> HarnessTool[Any, Any]:
    if execution_limiter is None:
        return create_codemode_tool(
            capabilities=capabilities,
            limits=limits or CodeModeLimits(),
            remote_required=False,
        )
    return create_codemode_tool(
        capabilities=capabilities,
        limits=limits or CodeModeLimits(),
        execution_limiter=execution_limiter,
        remote_required=False,
    )


def utility_from_tool(
    wrapped: HarnessTool, result_adapter: Callable[..., Any]
) -> Callable[..., Any]:
    """Reuse result-policy fixtures as plain utilities (no harness context needed)."""

    async def utility(*args: Any, **kwargs: Any) -> Any:
        arguments = codemode_module._scoped_tool_arguments(wrapped, args, kwargs)
        value = wrapped.input_model.model_validate(arguments)
        context = ToolCallContext(
            harness=AgentHarness(model="test", model_client=UnusedModel()),
            name=wrapped.name,
        )
        output = await wrapped.handler(context, value)
        return result_adapter(wrapped, output)

    utility.__name__ = wrapped.name
    setattr(
        utility,
        "__signature__",
        inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in wrapped.parameters.get("properties", {})
            ]
            + [inspect.Parameter("extra", inspect.Parameter.VAR_KEYWORD)]
        ),
    )
    return utility


@pytest.mark.asyncio
async def test_codemode_calls_registered_tools_and_returns_output() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[upper],
        disabled_core_tools=[
            "remember",
            "recall",
            "forget",
            "spawn_agent",
            "send_message",
            "wait_agent",
            "compact",
            "search_tools",
            "activate_tools",
            "call_tool",
        ],
    )

    result = await codemode.execute(
        ToolCallContext(harness=harness, name=codemode.name),
        CodemodeInput(
            code="result = upper(value='hello')\noutput(result['value'])"
        ).model_dump(),
    )

    assert result.value == "HELLO"


@pytest.mark.asyncio
async def test_codemode_counts_nested_tool_calls() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[upper],
        usage_limits=UsageLimits(max_tool_calls=1),
    )

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code="upper(value='one')\nupper(value='two')").model_dump(),
        )


@pytest.mark.asyncio
async def test_codemode_propagates_tool_validation_errors() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[upper],
    )

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code="upper(missing='value')").model_dump(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("output(sum(i * i for i in range(1, 101)))", 338350),
        (
            "total = 0\nfor i in range(1, 101):\n    total += i * i\noutput(total)",
            338350,
        ),
        ("output(datetime.date(1976, 7, 4).strftime('%A'))", "Sunday"),
        (
            "output(datetime.datetime.strptime('2020-01-02', '%Y-%m-%d').day)",
            2,
        ),
    ],
)
async def test_codemode_supports_common_aggregation_patterns(
    code: str, expected: int
) -> None:
    harness = AgentHarness(model="test", model_client=UnusedModel())

    result = await codemode.execute(
        ToolCallContext(harness=harness, name=codemode.name),
        CodemodeInput(code=code).model_dump(),
    )

    assert result.value == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("output(", "Generated code execution failed: Line 1: SyntaxError"),
        ("output(1 / 0)", r"Generated code execution failed \(ZeroDivisionError\)"),
        ("import os", r"Generated code execution failed \(ImportError\)"),
        (
            "raise SyntaxError('leak')",
            r"Generated code execution failed \(SyntaxError\)$",
        ),
        (
            "output(missing_helper(1))",
            r"Generated code execution failed \(NameError: missing_helper\)$",
        ),
        (
            "def f():\n    count = count + 1\nf()",
            r"Generated code execution failed \(UnboundLocalError: count\)$",
        ),
        (
            "raise NameError('secret_token')",
            r"Generated code execution failed \(NameError\)$",
        ),
    ],
)
async def test_codemode_reports_error_kind(code: str, expected: str) -> None:
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match=expected):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code=code).model_dump(),
        )


@pytest.mark.asyncio
async def test_codemode_name_error_redacts_runtime_tool_values_passed_as_name() -> None:
    @tool()
    async def get_secret(_context: ToolCallContext, _input: UpperInput) -> UpperOutput:
        return UpperOutput(value="sensitive_runtime_identifier")

    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, get_secret]
    )

    with pytest.raises(
        RuntimeError, match=r"^Generated code execution failed \(NameError\)$"
    ):
        await scoped.execute(
            _ctx(harness),
            {
                "code": (
                    "res = get_secret(value='x')\n"
                    "raise NameError('leak', name=res['value'])"
                )
            },
        )
    assert (
        redacted_error(
            NameError("leak", name="not-an-identifier!"),
            source="x = 1",
        )
        == "Generated code execution failed (NameError)"
    )


@pytest.mark.asyncio
async def test_codemode_preserves_context_when_calling_tools() -> None:
    request_context = ContextVar("request_context", default="missing")
    call_ids: list[str | None] = []

    @tool()
    async def read_context(
        context: ToolCallContext, _input_value: UpperInput
    ) -> UpperOutput:
        call_ids.append(context.id)
        return UpperOutput(value=request_context.get())

    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[read_context]
    )
    token = request_context.set("available")
    try:
        result = await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name, id="outer-call"),
            CodemodeInput(
                code="result = read_context(value='unused')\noutput(result['value'])"
            ).model_dump(),
        )
    finally:
        request_context.reset(token)

    assert result.value == "available"
    assert len(call_ids) == 1
    assert call_ids[0] is not None
    assert call_ids[0] != "outer-call"


@pytest.mark.asyncio
async def test_codemode_enforces_runtime_limit() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        usage_limits=UsageLimits(max_codemode_runtime_seconds=0.1),
    )

    with pytest.raises(RuntimeError, match="timed out"):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code="while True: pass").model_dump(),
        )


@pytest.mark.asyncio
async def test_codemode_blocks_process_control_exceptions() -> None:
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code="raise SystemExit(1)").model_dump(),
        )


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "darwin", reason="RLIMIT_AS is unreliable on macOS")
async def test_codemode_enforces_memory_limit() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        usage_limits=UsageLimits(max_codemode_memory_bytes=512 * 1024 * 1024),
    )

    with pytest.raises(RuntimeError):
        await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code="output('x' * (1024 * 1024 * 1024))").model_dump(),
        )


@pytest.mark.asyncio
async def test_codemode_includes_active_tools_and_additional_utilities() -> None:
    seen_call_ids: list[str | None] = []

    @tool(name="hidden_upper")
    async def hidden_upper(
        context: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        seen_call_ids.append(context.id)
        return UpperOutput(value=input_value.value.upper())

    @tool()
    async def lower(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        return UpperOutput(value=input_value.value.lower())

    def double_string(input_string: str) -> str:
        return input_string * 2

    runner = RecordingRunner(
        [
            worker_task("hidden_upper", "hello"),
            worker_task("double_string", "hello"),
            worker_task("output", "done"),
        ]
    )
    scoped = create_codemode_tool(
        capabilities=[double_string],
        runner=runner,
    )
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[scoped, lower, hidden_upper],
        disabled_core_tools=[
            "remember",
            "recall",
            "forget",
            "spawn_agent",
            "send_message",
            "wait_agent",
            "compact",
            "search_tools",
            "activate_tools",
            "call_tool",
        ],
    )

    result = await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name, id="outer-call"),
        {"code": "hidden_upper('hello'); output('done')", "question": "Why?"},
    )

    assert result.value == "done"
    assert len(seen_call_ids) == 1
    assert seen_call_ids[0] is not None
    assert seen_call_ids[0] != "outer-call"
    assert set(runner.requests[0].function_names["harness"]) == {
        "hidden_upper",
        "lower",
        "double_string",
        "output",
    }
    assert runner.requests[0].code == "hidden_upper('hello'); output('done')"
    assert runner.requests[0].question == "Why?"
    assert runner.requests[0].redact_errors is True
    assert runner.results[0] == ("hidden_upper", {"value": "HELLO"})
    assert runner.results[1] == ("double_string", "hellohello")


@pytest.mark.asyncio
async def test_remote_required_false_forces_isolated_process_with_ambient_remote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        codemode_module.settings, "sandbox_socket", "/ambient-sandbox.sock"
    )
    monkeypatch.setattr(codemode_module.settings, "sandbox_token", "ambient-token")

    @tool()
    async def lower(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        return UpperOutput(value=input_value.value.lower())

    scoped = create_codemode_tool(
        remote_required=False,
    )
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[scoped, lower, upper],
    )

    result = await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name),
        {
            "code": "result = upper(value='hello')\noutput(result['value'])",
        },
    )

    assert result.value == "HELLO"
    result = await scoped.execute(
        _ctx(harness), {"code": "output(lower(value='HELLO'))"}
    )
    assert result.value == {"value": "hello"}


@pytest.mark.asyncio
async def test_codemode_active_tool_results_are_raw_json() -> None:
    runner = RecordingRunner(
        [worker_task("lookup", value="hello"), worker_task("output", None)]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[lookup])

    await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name),
        {"code": "lookup(value='hello'); output('done')"},
    )

    assert runner.results == [
        ("lookup", {"value": "HELLO", "secret": "internal"}),
        ("output", None),
    ]


@pytest.mark.asyncio
async def test_codemode_orchestrates_tools_sync_and_async_utilities() -> None:
    def double_string(input_string: str, /, *, suffix: str = "!") -> str:
        return input_string * 2 + suffix

    async def times_two(input: int = 2) -> int:
        await asyncio.sleep(0)
        return input * 2

    utilities = [double_string, times_two]
    scoped = create_codemode_tool(capabilities=utilities, remote_required=False)
    utilities.clear()  # The factory captures the iterable, not the mutable list.
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, upper]
    )
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": "text = double_string('hi')\ntext = upper(value=text)\noutput([text['value'], times_two(), times_two(input=3)])"
        },
    )
    assert result.value == ["HIHI!", 4, 6]
    assert harness.usage.tool_calls == 4


@pytest.mark.asyncio
async def test_codemode_resolves_lazy_tools_for_each_invocation() -> None:
    lazy = HarnessTool("lazy_upper", upper.handler, lazy_load=True)
    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, lazy]
    )

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await scoped.execute(
            _ctx(harness), {"code": "output(lazy_upper(value='hello'))"}
        )

    await harness.activate_tools([lazy.name])
    result = await scoped.execute(
        _ctx(harness), {"code": "output(lazy_upper(value='hello'))"}
    )
    assert result.value == {"value": "HELLO"}


@pytest.mark.asyncio
async def test_codemode_excludes_other_codemode_instances_and_core_tools() -> None:
    runner = RecordingRunner([worker_task("output", None)])
    scoped = create_codemode_tool(runner=runner)
    other = create_codemode_tool(name="execute_python", runner=runner)
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, other]
    )
    await scoped.execute(_ctx(harness), {"code": "output(None)"})
    names = set(runner.requests[0].function_names["harness"])
    assert names == {"output"}


@pytest.mark.asyncio
async def test_codemode_rejects_core_tool_callbacks() -> None:
    runner = CatchingRunner(
        [worker_task("remember", text="blocked"), worker_task("output", None)]
    )
    scoped = create_codemode_tool(runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[scoped])
    assert "remember" in {tool.name for tool in harness.iter_tools()}
    with pytest.raises(ValueError, match="Unknown Code Mode capability: remember"):
        await scoped.execute(
            _ctx(harness), {"code": "remember(text='blocked'); output(None)"}
        )
    assert harness.usage.tool_calls == 0
    assert runner.errors == ["Unknown Code Mode capability: remember"] * 2


@pytest.mark.asyncio
async def test_model_receives_single_active_tool_example() -> None:
    class CatalogInput(BaseModel):
        query: str
        limit: int = 10

    class CatalogOutput(BaseModel):
        name: str
        data: dict[str, Any]

    @tool(
        description="A long catalog description that should not be repeated in Code Mode"
    )
    async def list_data_catalog(
        _context: ToolCallContext, input_value: CatalogInput
    ) -> CatalogOutput:
        return CatalogOutput(name=input_value.query, data={"count": input_value.limit})

    class CapturingModel(UnusedModel):
        def __init__(self) -> None:
            self.descriptions: list[str] = []

        async def stream(self, **kwargs: Any) -> AsyncIterator[ModelDelta]:
            self.descriptions.append(
                next(
                    item.description
                    for item in kwargs["tools"]
                    if item.name == "codemode"
                )
            )
            yield ModelDelta(text="done")

    model = CapturingModel()
    scoped = local_codemode()
    lazy = HarnessTool("lazy_upper", upper.handler, lazy_load=True)
    harness = AgentHarness(
        model="test", model_client=model, tools=[scoped, list_data_catalog, lazy]
    )
    await harness.llm()
    description = model.descriptions[-1]
    assert 'result = list_data_catalog(query="...")\noutput(result)' in description
    assert "A long catalog description" not in description
    assert '"properties"' not in description
    assert "remember(" not in description
    assert "list_data_catalog(" not in scoped.description

    result = await scoped.execute(
        _ctx(harness),
        {
            "code": "result = list_data_catalog(query='sales')\noutput(result['data']['count'])"
        },
    )
    assert result.value == 10


@pytest.mark.asyncio
async def test_codemode_description_is_stable_when_lazy_tools_activate() -> None:
    class CapturingModel:
        def __init__(self) -> None:
            self.descriptions: list[str] = []

        async def stream(self, **kwargs) -> AsyncIterator[ModelDelta]:
            self.descriptions.append(
                next(
                    item.description
                    for item in kwargs["tools"]
                    if item.name == "codemode"
                )
            )
            yield ModelDelta(text="done")

    model = CapturingModel()
    scoped = local_codemode()
    lazy = HarnessTool("lazy_upper", upper.handler, lazy_load=True)
    harness = AgentHarness(model="test", model_client=model, tools=[scoped, lazy])

    await harness.llm()
    await harness.activate_tools([lazy.name])
    await harness.llm()

    assert len(model.descriptions) == 2
    assert model.descriptions[0] == model.descriptions[1]
    assert "lazy_upper(" not in model.descriptions[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("by_alias", [False, True])
async def test_codemode_returns_serialized_nested_and_root_outputs(
    by_alias: bool,
) -> None:
    class Empty(BaseModel):
        pass

    class Record(BaseModel):
        model_config = {"serialize_by_alias": by_alias}
        name: str = Field(serialization_alias="public_name")
        score: int | None = None

        @field_serializer("score")
        def serialize_score(self, value: int | None) -> str:
            return str(value)

    class Records(RootModel[list[Record]]):
        pass

    @tool()
    async def records(_context: ToolCallContext, _input: Empty) -> Records:
        return Records([Record(name="sales", score=2)])

    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, records]
    )
    name_key = "public_name" if by_alias else "name"
    result = await scoped.execute(_ctx(harness), {"code": "output(records())"})
    assert result.value == [{name_key: "sales", "score": "2"}]


@pytest.mark.asyncio
async def test_codemode_utility_collisions_do_not_shadow_tools() -> None:
    def upper(value: str) -> str:
        return value

    scoped = local_codemode(upper)
    conflicting = HarnessTool("upper", lookup.handler)
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[conflicting]
    )
    with pytest.raises(ValueError, match="utility conflicts with active tool: upper"):
        await scoped.execute(_ctx(harness), {"code": "output(upper('hello'))"})


@pytest.mark.asyncio
async def test_inherited_codemode_uses_the_executing_child_harness() -> None:
    class Empty(BaseModel):
        pass

    @tool()
    async def current_agent(context: ToolCallContext, _input: Empty) -> UpperOutput:
        return UpperOutput(value=context.harness.agent_id)

    scoped = local_codemode()
    parent = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, current_agent]
    )
    child = parent._create_child("child-agent", include_history=False)
    result = await child._tools["codemode"].execute(
        _ctx(child), {"code": "output(current_agent())"}
    )
    assert result.value == {"value": "child-agent"}


@pytest.mark.asyncio
async def test_convenience_codemode_does_not_fall_back_when_remote_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codemode_module.settings, "sandbox_socket", "/configured.sock")
    monkeypatch.setattr(codemode_module.settings, "sandbox_token", None)
    harness = AgentHarness(model="test", model_client=UnusedModel())
    with pytest.raises(RuntimeError, match="SANDBOX_TOKEN is absent"):
        await codemode.execute(_ctx(harness), {"code": "output(None)"})


@pytest.mark.asyncio
async def test_codemode_provides_re_and_math_without_imports() -> None:
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "matches = re.findall('[0-9]+', 'a12b34')\n"
                "pattern = re.compile('[0-9]+')\n"
                "output([matches, math.sqrt(16), math.pi > 3, isinstance(pattern, re.Pattern)])"
            )
        },
    )
    assert result.value == [["12", "34"], 4.0, True, True]


@pytest.mark.asyncio
async def test_codemode_provides_statistics_itertools_and_decimal_without_imports() -> (
    None
):
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "totals = []\n"
                "for batch in itertools.batched([1, 2, 3, 4], 2):\n"
                "    totals += [sum(batch)]\n"
                "amount = decimal.Decimal('0.1') + decimal.Decimal('0.2')\n"
                "output([totals, statistics.mean(totals), str(amount)])"
            )
        },
    )
    assert result.value == [[3, 7], 5, "0.3"]


@pytest.mark.asyncio
async def test_codemode_provides_datetime_without_imports() -> None:
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "start = datetime.datetime.fromisoformat('2026-01-30T10:00:00+00:00')\n"
                "due = start + datetime.timedelta(days=3)\n"
                "output([due.date().isoformat(), (due - start).days, due.weekday()])"
            )
        },
    )
    assert result.value == ["2026-02-02", 3, 0]


@pytest.mark.asyncio
async def test_codemode_provides_collections_heapq_bisect_and_aggregate_builtins() -> (
    None
):
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "rows = [{'s': 'open', 'n': 3}, {'s': 'done', 'n': 9}, {'s': 'open', 'n': 5}]\n"
                "counts = collections.Counter(row['s'] for row in rows)\n"
                "totals = collections.defaultdict(int)\n"
                "for row in rows:\n"
                "    totals[row['s']] = totals[row['s']] + row['n']\n"
                "values = sorted(row['n'] for row in rows)\n"
                "output([\n"
                "    counts.most_common(1)[0][0],\n"
                "    dict(totals),\n"
                "    heapq.nlargest(2, values),\n"
                "    bisect.bisect_left(values, 5),\n"
                "    [min(values), max(values), any(v > 8 for v in values), all(v > 0 for v in values)],\n"
                "    list(map(str, filter(lambda v: v > 3, reversed(values)))),\n"
                "    next(iter(values)),\n"
                "    next((v for v in values if v > 100), None),\n"
                "])"
            )
        },
    )
    assert result.value == [
        "open",
        {"open": 8, "done": 9},
        [9, 5],
        1,
        [3, 9, True, True],
        ["9", "5"],
        3,
        None,
    ]


@pytest.mark.asyncio
async def test_every_advertised_builtin_works_in_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    match = re.search(
        r"builtins including ([^.]+)\.", codemode_module.CODEMODE_USAGE_GUIDANCE
    )
    assert match is not None
    advertised = [
        token.strip()
        for part in match.group(1).replace(", and ", ", ").split(",")
        if (token := part.strip())
    ]
    assert {
        "len",
        "range",
        "sum",
        "sorted",
        "min",
        "max",
        "any",
        "all",
        "map",
        "filter",
        "reversed",
        "enumerate",
        "zip",
        "set",
        "iter",
        "next",
    }.issubset(advertised)

    # Simulate older RestrictedPython (< 8.5) where `sorted` and `zip` are absent
    # from `safe_builtins` so the worker's explicit builtins table is exercised.
    stripped_safe_builtins = {
        k: v
        for k, v in worker_module.safe_builtins.items()
        if k not in {"sorted", "zip", "enumerate", "set"}
    }
    monkeypatch.setattr(worker_module, "safe_builtins", stripped_safe_builtins)

    builtin_probes: dict[str, tuple[str, Any]] = {
        "len": ("len([1, 2, 3])", 3),
        "range": ("list(range(3))", [0, 1, 2]),
        "sum": ("sum([2, 1])", 3),
        "sorted": ("sorted([2, 1])", [1, 2]),
        "min": ("min([3, 1, 2])", 1),
        "max": ("max([3, 1, 2])", 3),
        "any": ("any([False, True])", True),
        "all": ("all([True, True])", True),
        "map": ("list(map(str, [1, 2]))", ["1", "2"]),
        "filter": ("list(filter(None, [0, 1, 2]))", [1, 2]),
        "reversed": ("list(reversed([1, 2]))", [2, 1]),
        "enumerate": (
            "[[i, v] for i, v in enumerate(['a', 'b'])]",
            [[0, "a"], [1, "b"]],
        ),
        "zip": ("[[a, b] for a, b in zip([1, 2], ['x', 'y'])]", [[1, "x"], [2, "y"]]),
        "set": (
            "s = set([1, 2, 2])\ns.add(3)\ns.discard(1)\nsorted(s.union({4}))",
            [2, 3, 4],
        ),
        "iter": ("list(iter([4, 5]))", [4, 5]),
        "next": ("next(iter([9]))", 9),
    }
    assert set(advertised) == set(builtin_probes)

    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    for name in advertised:
        expr_or_block, expected = builtin_probes[name]
        code = (
            f"{expr_or_block.rsplit(chr(10), 1)[0]}\noutput({expr_or_block.rsplit(chr(10), 1)[1]})"
            if "\n" in expr_or_block
            else f"output({expr_or_block})"
        )
        res = await scoped.execute(_ctx(harness), {"code": code})
        assert res.value == expected, f"Builtin {name!r} failed"
        # Also verify in the real isolated subprocess worker
        iso_res = await codemode.execute(
            ToolCallContext(harness=harness, name=codemode.name),
            CodemodeInput(code=code).model_dump(),
        )
        assert iso_res.value == expected, f"Builtin {name!r} failed in isolated worker"


@pytest.mark.asyncio
async def test_codemode_supports_container_methods_and_item_writes_on_tool_results() -> (
    None
):
    class Empty(BaseModel):
        pass

    class Rows(BaseModel):
        rows: list[dict[str, Any]]

    @tool()
    async def get_counts(_context: ToolCallContext, _input: Empty) -> Rows:
        return Rows(
            rows=[{"status": "completed", "count": 10}, {"status": "open", "count": 4}]
        )

    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, get_counts]
    )
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "result = get_counts()\n"
                "counts = list()\n"
                "by_status = dict()\n"
                "for row in result.get('rows', []):\n"
                "    counts.append(row.get('count', 0))\n"
                "    by_status[row['status'].upper()] = counts[-1]\n"
                "summary = {'temporary': True}\n"
                "summary.update({'total': sum(counts)})\n"
                "summary['mean'] = statistics.mean(counts)\n"
                "summary.setdefault('truncated', False)\n"
                "del summary['temporary']\n"
                "copied = counts.copy()\n"
                "copied[0] = 99\n"
                "copied[1:2] = [77, 55]\n"
                "copied.pop()\n"
                "names = tuple(by_status.keys())\n"
                "pairs = [[name, value] for name, value in by_status.items()]\n"
                "output({'counts': counts, 'summary': summary, 'copied': copied, 'names': names, 'pairs': pairs})"
            )
        },
    )
    assert result.value == {
        "counts": [10, 4],
        "summary": {"total": 14, "mean": 7, "truncated": False},
        "copied": [99, 77],
        "names": ["COMPLETED", "OPEN"],
        "pairs": [["COMPLETED", 10], ["OPEN", 4]],
    }


@pytest.mark.asyncio
async def test_codemode_traverses_approved_class_instance_and_property_attributes() -> (
    None
):
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "amount = decimal.Decimal.from_float(0.5).quantize(decimal.Decimal('0.01'))\n"
                "match = re.search('(x+)', 'xxx')\n"
                "pattern = re.compile('x')\n"
                "distribution = statistics.NormalDist(mu=2, sigma=1)\n"
                "output([str(amount), decimal.getcontext().prec > 0, match.group(1), "
                "match.re.pattern, re.Pattern.findall(pattern, 'xx'), "
                "distribution.mean, distribution.cdf(2)])"
            )
        },
    )
    assert result.value == ["0.50", True, "xxx", "(x+)", ["x", "x"], 2, 0.5]


@pytest.mark.parametrize(
    "module_name", ["unapproved", "decimal.internal", "decimal_helpers"]
)
def test_attribute_guard_checks_actual_type_module_not_instance_metadata(
    module_name: str,
) -> None:
    class Unapproved:
        public = "blocked"

    Unapproved.__module__ = module_name
    instance = Unapproved()
    instance.__module__ = "decimal"
    with pytest.raises(AttributeError, match="Object attributes are unavailable"):
        guarded_module_attribute(instance, "public")
    with pytest.raises(AttributeError, match="Object attributes are unavailable"):
        guarded_module_attribute(Unapproved, "public")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "import os\noutput(os.getcwd())",
        "output(math.__dict__)",
        "output(re.enum.global_enum)",
        "output(re.search('x', 'x').__class__)",
        "output(re.Pattern.__module__)",
        "output(decimal.Decimal('0.1').__class__)",
        "output('x'.format())",
        "output('x'.format_map({}))",
        "output(str.format('{0.__class__}', 'x'))",
        "output((1).bit_length())",
        "output(open('unapproved-file'))",
        "math.pi = 0\noutput(math.pi)",
        "decimal.getcontext().prec = 2\noutput(decimal.getcontext().prec)",
        "str.custom = 'blocked'\noutput(str.custom)",
    ],
)
async def test_codemode_module_support_does_not_allow_object_traversal(
    code: str,
) -> None:
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await scoped.execute(_ctx(harness), {"code": code})


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_nested_unprojected_models() -> None:
    def wrap_model(
        _tool: HarnessTool[Any, UpperOutput], output: UpperOutput
    ) -> dict[str, BaseModel]:
        return {"wrapped": output}

    runner = RecordingRunner(
        [worker_task("upper", value="hello"), worker_task("output", None)]
    )
    scoped = create_codemode_tool(
        capabilities=(utility_from_tool(upper, result_adapter=wrap_model),),
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="Code Mode capability 'upper' failed"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "upper(value='hello')"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_nested_models_in_output() -> None:
    runner = RecordingRunner(
        [worker_task("output", {"items": [UpperOutput(value="unsafe")]})]
    )
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(TypeError, match="must not contain Pydantic model values"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "output({'items': []})"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_normalizes_adapter_results_as_strict_json() -> None:
    def project(
        _tool: HarnessTool[Any, UpperOutput], output: UpperOutput
    ) -> dict[str, Any]:
        return {"value": output.value, "positions": (1, 2)}

    runner = RecordingRunner(
        [worker_task("upper", value="hello"), worker_task("output", None)]
    )
    scoped = create_codemode_tool(
        capabilities=(utility_from_tool(upper, result_adapter=project),),
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())

    await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name),
        {"code": "upper(value='hello'); output('done')"},
    )

    assert runner.results == [
        ("upper", {"value": "HELLO", "positions": [1, 2]}),
        ("output", None),
    ]


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_reserved_model_marker() -> None:
    def project(
        _tool: HarnessTool[Any, UpperOutput], _output: UpperOutput
    ) -> dict[str, Any]:
        return {"wrapped": {"__model__": "Context"}}

    runner = RecordingRunner([worker_task("upper", value="hello")])
    scoped = create_codemode_tool(
        capabilities=(utility_from_tool(upper, result_adapter=project),),
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="Code Mode capability 'upper' failed"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "upper(value='hello')"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_non_finite_adapter_result() -> None:
    def project(
        _tool: HarnessTool[Any, UpperOutput], _output: UpperOutput
    ) -> dict[str, float]:
        return {"score": float("nan")}

    runner = RecordingRunner([worker_task("upper", value="hello")])
    scoped = create_codemode_tool(
        capabilities=(utility_from_tool(upper, result_adapter=project),),
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="Code Mode capability 'upper' failed"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "upper(value='hello')"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_normalizes_output_as_strict_json() -> None:
    runner = RecordingRunner(
        [worker_task("output", {"positions": (1, 2), "complete": True})]
    )
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    result = await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name),
        {"code": "output({'positions': (1, 2), 'complete': True})"},
    )

    assert result.value == {"positions": [1, 2], "complete": True}


@pytest.mark.asyncio
async def test_scoped_codemode_requires_output() -> None:
    scoped = create_codemode_tool(capabilities=(), runner=RecordingRunner([]))
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(ValueError, match=r"must call output\(value\) exactly once"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "pass"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_repeated_output() -> None:
    runner = RecordingRunner(
        [worker_task("output", "first"), worker_task("output", "second")]
    )
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(ValueError, match=r"output\(value\) may only be called once"):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "output('first'); output('second')"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_rejects_reserved_model_marker_in_output() -> None:
    runner = RecordingRunner(
        [worker_task("output", {"wrapped": {"__model__": "Context"}})]
    )
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(
        ValueError,
        match="Code Mode output cannot contain the reserved '__model__' key",
    ):
        await scoped.execute(
            ToolCallContext(harness=harness, name=scoped.name),
            {"code": "output({'wrapped': {'__model__': 'Context'}})"},
        )


@pytest.mark.asyncio
async def test_scoped_codemode_uses_normal_tool_validation() -> None:
    invalid_input_runner = RecordingRunner([worker_task("upper", missing="value")])
    input_scoped = create_codemode_tool(
        runner=invalid_input_runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[upper])

    with pytest.raises(RuntimeError, match=r"capability 'upper' failed \(ValueError\)"):
        await input_scoped.execute(
            ToolCallContext(harness=harness, name=input_scoped.name),
            {"code": "upper(missing='value')"},
        )

    @tool()
    async def invalid_output(
        _context: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        return UpperInput(value=input_value.value)  # type: ignore[return-value]

    invalid_output_runner = RecordingRunner(
        [worker_task("invalid_output", value="hello")]
    )
    output_scoped = create_codemode_tool(
        runner=invalid_output_runner,
    )
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[invalid_output]
    )
    with pytest.raises(
        RuntimeError, match=r"capability 'invalid_output' failed \(ValidationError\)"
    ):
        await output_scoped.execute(
            ToolCallContext(harness=harness, name=output_scoped.name),
            {"code": "invalid_output(value='hello')"},
        )


@pytest.mark.asyncio
async def test_scoped_positional_arguments_follow_advertised_alias_order() -> None:
    class AliasedInput(BaseModel):
        value: str = Field(alias="public")

    @tool(description="Use an aliased public argument")
    async def aliased(
        _context: ToolCallContext, input_value: AliasedInput
    ) -> UpperOutput:
        return UpperOutput(value=input_value.value.upper())

    runner = RecordingRunner(
        [worker_task("aliased", "hello"), worker_task("output", None)]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[aliased])

    await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name),
        {"code": "aliased('hello'); output('done')"},
    )

    definition = runner.requests[0].function_names["harness"]["aliased"]
    assert list(definition.parameters) == ["public"]
    assert '"public"' not in scoped.description
    assert runner.results == [
        ("aliased", {"value": "HELLO"}),
        ("output", None),
    ]


@pytest.mark.asyncio
async def test_scoped_codemode_counts_nested_calls_as_ordinary_usage() -> None:
    runner = RecordingRunner(
        [
            worker_task("upper", value="one"),
            worker_task("upper", value="two"),
            worker_task("output", None),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[scoped, upper],
        usage_limits=UsageLimits(max_tool_calls=3),
    )

    await harness._execute_tool_calls(
        [
            HarnessToolCall(
                id="outer-call",
                name=scoped.name,
                arguments={
                    "code": "upper(value='one'); upper(value='two'); output('done')"
                },
            )
        ]
    )

    assert harness.usage.tool_calls == 3


@pytest.mark.asyncio
async def test_scoped_codemode_assigns_unique_nested_call_ids() -> None:
    call_ids: list[str | None] = []

    @tool()
    async def record_id(
        context: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        call_ids.append(context.id)
        return UpperOutput(value=input_value.value)

    runner = RecordingRunner(
        [
            worker_task("record_id", value="one"),
            worker_task("record_id", value="two"),
            worker_task("output", None),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[record_id])

    await scoped.execute(
        ToolCallContext(harness=harness, name=scoped.name, id="outer-call"),
        {"code": "record_id(value='one'); record_id(value='two'); output('done')"},
    )

    assert len(call_ids) == 2
    assert all(call_id is not None for call_id in call_ids)
    assert len(set(call_ids)) == 2
    assert "outer-call" not in call_ids


@pytest.mark.parametrize(
    "name",
    [
        "codemode",
        "output",
        "print",
        "printed",
        "save",
        "question",
        "agent_id",
        "dataclass",
        "Chunk",
        "Context",
        "List",
        "Any",
        "Dict",
    ],
)
def test_scoped_codemode_rejects_reserved_capability_names(name: str) -> None:
    def reserved(value: str) -> str:
        return value

    reserved.__name__ = name

    with pytest.raises(ValueError, match="reserved"):
        create_codemode_tool(capabilities=[reserved])


@pytest.mark.parametrize(
    "name",
    [
        "not-valid",
        "two words",
        "class",
        "1tool",
        "_private",
        "café",
        "ｏｕｔｐｕｔ",
    ],
)
def test_scoped_codemode_rejects_invalid_capability_names(name: str) -> None:
    def invalid(value: str) -> str:
        return value

    invalid.__name__ = name

    with pytest.raises(ValueError, match="ASCII public Python identifier"):
        create_codemode_tool(capabilities=[invalid])


def test_scoped_codemode_rejects_duplicate_capability_names() -> None:
    def duplicate(value: str) -> str:
        return value

    with pytest.raises(ValueError, match="must be unique"):
        create_codemode_tool(capabilities=[duplicate, duplicate])


@pytest.mark.asyncio
async def test_codemode_preserves_agent_id_function_arguments() -> None:
    def routed(agent_id: str) -> str:
        return agent_id

    class AgentInput(BaseModel):
        agent_id: str

    @tool()
    async def routed_tool(_context: ToolCallContext, value: AgentInput) -> UpperOutput:
        return UpperOutput(value=value.agent_id)

    scoped = local_codemode(routed)
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[routed_tool]
    )
    result = await scoped.execute(
        _ctx(harness),
        {
            "code": "value = routed(agent_id='child')\noutput(routed_tool(agent_id=value))"
        },
    )
    assert result.value == {"value": "child"}


def test_codemode_rejects_tools_as_additional_utilities() -> None:
    with pytest.raises(TypeError, match="Python functions, not tools"):
        create_codemode_tool(capabilities=[upper])


def test_codemode_description_includes_only_utility_signatures() -> None:
    def double_string(input_string: str) -> str:
        return input_string * 2

    def times_two(input: int) -> int:
        return input * 2

    scoped = create_codemode_tool(capabilities=[double_string, times_two])
    custom = create_codemode_tool(
        capabilities=[double_string],
        description="Custom orchestration instructions.",
    )

    assert "- double_string(input_string: str) -> str" in scoped.description
    assert "- times_two(input: int) -> int" in scoped.description
    assert "JSON Schema" not in scoped.description
    assert "output(value) exactly once" in scoped.description
    assert "do not use print()" in scoped.description
    assert "output(x)" in scoped.description
    assert "Custom orchestration instructions." in custom.description
    assert "- double_string(input_string: str) -> str" in custom.description


def test_compatibility_codemode_description_explains_output_contract() -> None:
    assert "output(value) exactly once" in codemode.description
    assert "do not use print()" in codemode.description


@pytest.mark.asyncio
async def test_codemode_returns_structured_json_instead_of_formatted_context() -> None:
    @tool(
        context_factory=lambda output: HarnessContextReference(
            type=HarnessContextType.STRUCTURED,
            content={"value": output.value},
        )
    )
    async def lookup(_: AgentHarness, input_value: UpperInput) -> SensitiveOutput:
        return SensitiveOutput(value=input_value.value.upper(), secret="internal")

    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, lookup]
    )

    result = await scoped.execute(
        _ctx(harness),
        {"code": "result = lookup(value='hello')\noutput(result)"},
    )

    assert result.value == {"value": "HELLO", "secret": "internal"}


@pytest.mark.asyncio
async def test_scoped_codemode_sanitizes_formatted_context_events() -> None:
    @tool()
    async def lookup(_: AgentHarness, input_value: UpperInput) -> SensitiveOutput:
        return SensitiveOutput(value=input_value.value, secret="internal-secret")

    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[lookup])

    await scoped.execute(_ctx(harness), {"code": "lookup(value='safe'); output(None)"})

    events = [event async for event in harness.history()]
    completed = next(
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED and event.payload.get("nested")
    )
    assert completed.payload["result"]["type"] == "object"
    assert completed.payload["result"]["entries"][1]["value"] == "[REDACTED]"
    assert "internal-secret" not in str(completed.payload)


@pytest.mark.asyncio
async def test_scoped_codemode_does_not_persist_opaque_string_results() -> None:
    def project(_tool: HarnessTool, _output: BaseModel) -> str:
        return "authorization: Bearer projected-secret"

    scoped = local_codemode(utility_from_tool(upper, result_adapter=project))
    harness = AgentHarness(model="test", model_client=UnusedModel())

    await scoped.execute(_ctx(harness), {"code": "upper(value='safe'); output(None)"})

    events = [event async for event in harness.history()]
    completed = next(
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED and event.payload.get("nested")
    )
    assert completed.payload["result"] == {"type": "string", "utf8_bytes": 38}
    assert "projected-secret" not in str(completed.payload)


@pytest.mark.asyncio
async def test_scoped_codemode_does_not_persist_nested_opaque_strings() -> None:
    def project(_tool: HarnessTool, _output: BaseModel) -> dict[str, object]:
        return {
            "value": "authorization: Bearer nested-secret",
            "items": ["another-secret"],
        }

    scoped = local_codemode(utility_from_tool(upper, result_adapter=project))
    harness = AgentHarness(model="test", model_client=UnusedModel())

    await scoped.execute(_ctx(harness), {"code": "upper(value='safe'); output(None)"})

    events = [event async for event in harness.history()]
    completed = next(
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED and event.payload.get("nested")
    )
    assert completed.payload["result"] == {
        "type": "object",
        "entries": [
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": {"type": "string", "utf8_bytes": 35},
            },
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": {
                    "type": "array",
                    "items": [{"type": "string", "utf8_bytes": 14}],
                },
            },
        ],
    }
    assert "secret" not in str(completed.payload)


@pytest.mark.asyncio
async def test_scoped_codemode_treats_json_looking_strings_as_opaque() -> None:
    def project(_tool: HarnessTool, _output: BaseModel) -> str:
        return '{"score":1e9999}'

    scoped = local_codemode(utility_from_tool(upper, result_adapter=project))
    harness = AgentHarness(model="test", model_client=UnusedModel())

    await scoped.execute(_ctx(harness), {"code": "upper(value='safe'); output(None)"})

    events = [event async for event in harness.history()]
    completed = next(
        event
        for event in events
        if event.type == HarnessEventType.TOOL_COMPLETED and event.payload.get("nested")
    )
    assert completed.payload["result"] == {
        "type": "string",
        "utf8_bytes": len('{"score":1e9999}'.encode()),
    }


def test_event_sanitizer_bounds_large_list() -> None:
    sanitized = codemode_module._sanitize_event_value(list(range(100_000)))

    assert sanitized["type"] == "array"
    assert len(sanitized["items"]) == codemode_module._EVENT_SANITIZE_MAX_ITEMS
    assert sanitized["truncated"] == {
        "reason": "item_limit",
        "omitted_items": 100_000 - codemode_module._EVENT_SANITIZE_MAX_ITEMS,
    }


def test_event_sanitizer_bounds_large_dictionary() -> None:
    sanitized = codemode_module._sanitize_event_value(
        {f"untrusted-key-{index}": index for index in range(100_000)}
    )

    assert sanitized["type"] == "object"
    assert len(sanitized["entries"]) == codemode_module._EVENT_SANITIZE_MAX_ITEMS
    assert sanitized["truncated"] == {
        "reason": "item_limit",
        "omitted_entries": 100_000 - codemode_module._EVENT_SANITIZE_MAX_ITEMS,
    }
    assert "untrusted-key" not in str(sanitized)


def test_event_sanitizer_enforces_global_node_budget() -> None:
    sanitized = codemode_module._sanitize_event_value(
        [[0] * codemode_module._EVENT_SANITIZE_MAX_ITEMS for _ in range(10_000)]
    )

    assert sanitized["truncated"]["reason"] == "node_budget"
    assert len(sanitized["items"]) < codemode_module._EVENT_SANITIZE_MAX_ITEMS
    assert sanitized["items"][-1]["truncated"]["reason"] == "node_budget"


def test_event_sanitizer_enforces_depth_limit() -> None:
    value: Any = 0
    for _ in range(100):
        value = [value]

    sanitized = codemode_module._sanitize_event_value(value)
    for _ in range(codemode_module._EVENT_SANITIZE_MAX_DEPTH):
        sanitized = sanitized["items"][0]

    assert sanitized == {
        "type": "array",
        "items": [],
        "truncated": {"reason": "depth_limit", "omitted_items": 1},
    }


def test_scoped_worker_encoding_stops_before_traversing_wide_value() -> None:
    class TrackingList(list[int]):
        visited = 0

        def __iter__(self):
            for item in super().__iter__():
                self.visited += 1
                if self.visited >= 100:
                    pytest.fail("strict worker encoding traversed the full container")
                yield item

    value = TrackingList(range(100_000))

    with pytest.raises(ValueError, match="exceeds maximum size"):
        codemode_module._normalize_worker_value(value, 32, "Wide value")

    assert value.visited < 100


def test_scoped_worker_encoding_stops_before_traversing_wide_dictionary() -> None:
    class TrackingDict(dict[str, int]):
        visited = 0

        def items(self):
            for item in super().items():
                self.visited += 1
                if self.visited >= 100:
                    pytest.fail("strict worker encoding traversed the full dictionary")
                yield item

    value = TrackingDict({str(index): index for index in range(100_000)})

    with pytest.raises(ValueError, match="exceeds maximum size"):
        codemode_module._normalize_worker_value(value, 32, "Wide value")

    assert value.visited < 100


def test_scoped_source_sizing_stops_after_crossing_limit() -> None:
    class GuardedSource(str):
        def encode(self, *_args, **_kwargs):
            pytest.fail("source sizing encoded the complete source")

    source = GuardedSource("é" * 1_000_000)
    tracemalloc.start()
    try:
        assert codemode_module._utf8_exceeds_limit(source, 32)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 100_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "projection",
    [
        lambda _tool, _output: object(),
        lambda _tool, output: output,
        lambda _tool, _output: {"__model__": "Context", "value": "unsafe"},
    ],
)
async def test_scoped_codemode_rejects_unsafe_projected_results(
    projection: Any,
) -> None:
    scoped = local_codemode(utility_from_tool(upper, result_adapter=projection))
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[scoped])

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await scoped.execute(_ctx(harness), {"code": "upper(value='hello')"})


@pytest.mark.asyncio
async def test_scoped_codemode_enforces_source_result_and_output_byte_limits() -> None:
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[upper])
    source_limited = local_codemode(limits=CodeModeLimits(max_source_bytes=1))
    with pytest.raises(ValueError, match="source exceeds maximum size"):
        await source_limited.execute(_ctx(harness), {"code": "é"})

    result_limited = local_codemode(
        limits=CodeModeLimits(max_result_bytes=4),
    )
    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await result_limited.execute(_ctx(harness), {"code": "upper(value='hello')"})

    output_limited = local_codemode(limits=CodeModeLimits(max_output_bytes=4))
    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await output_limited.execute(_ctx(harness), {"code": "output('hello')"})


@pytest.mark.asyncio
async def test_scoped_codemode_result_policy_failure_remains_terminal_when_caught() -> (
    None
):
    calls: list[str] = []

    @tool()
    async def count(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    scoped = local_codemode(
        limits=CodeModeLimits(max_result_bytes=8),
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[count])
    code = """
try:
    count(value='one')
except Exception:
    pass
try:
    count(value='retry')
except Exception:
    pass
try:
    output('apparently-successful')
except Exception:
    pass
"""

    with pytest.raises(ValueError, match="result from count exceeds maximum size"):
        await scoped.execute(_ctx(harness), {"code": code})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["one"]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]


@pytest.mark.asyncio
async def test_scoped_codemode_preflights_isolated_result_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    @tool()
    async def transport_result(
        _: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    scoped = local_codemode(
        utility_from_tool(
            transport_result,
            result_adapter=lambda _tool, _output: "x" * 127,
        ),
        limits=CodeModeLimits(max_result_bytes=256),
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())
    monkeypatch.setattr(codemode_module, "MAX_PACKET_BYTES", 128)
    code = """
try:
    transport_result(value='one')
except Exception:
    pass
try:
    transport_result(value='retry')
except Exception:
    pass
try:
    output('apparently-successful')
except Exception:
    pass
"""

    with pytest.raises(ValueError, match="result transport.*exceeds maximum size"):
        await scoped.execute(_ctx(harness), {"code": code})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["one"]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert all(event.type != HarnessEventType.TOOL_COMPLETED for event in nested)


@pytest.mark.asyncio
async def test_scoped_codemode_preflights_remote_result_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    @tool()
    async def transport_result(
        _: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    runner = CatchingRunner(
        [
            worker_task("transport_result", value="one"),
            worker_task("transport_result", value="retry"),
            worker_task("output", "apparently-successful"),
        ]
    )
    scoped = create_codemode_tool(
        capabilities=(
            utility_from_tool(
                transport_result,
                result_adapter=lambda _tool, _output: "x" * 110,
            ),
        ),
        limits=CodeModeLimits(max_result_bytes=128),
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel())
    monkeypatch.setattr(codemode_module, "MAX_PACKET_BYTES", 128)

    with pytest.raises(ValueError, match="result transport.*exceeds maximum size"):
        await scoped.execute(_ctx(harness), {"code": "unused"})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["one"]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert all(event.type != HarnessEventType.TOOL_COMPLETED for event in nested)


@pytest.mark.asyncio
async def test_scoped_codemode_counts_nested_calls_once_and_enforces_local_limit() -> (
    None
):
    scoped = local_codemode(
        limits=CodeModeLimits(max_nested_calls=1),
    )
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[scoped, upper],
        usage_limits=UsageLimits(max_tool_calls=10),
    )

    await harness._execute_tool_calls(
        [
            HarnessToolCall(
                id="outer-call",
                name="codemode",
                arguments={"code": "upper(value='one')\nupper(value='two')"},
            )
        ]
    )

    assert harness.usage.tool_calls == 2
    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_scoped_codemode_nested_limit_remains_terminal_when_caught() -> None:
    calls: list[str] = []

    @tool()
    async def count(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    scoped = local_codemode(
        limits=CodeModeLimits(max_nested_calls=1),
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[count])
    code = """
count(value='one')
try:
    count(value='two')
except Exception:
    pass
try:
    count(value='three')
except Exception:
    pass
try:
    output('apparently-successful')
except Exception:
    pass
"""

    with pytest.raises(RuntimeError, match="nested call limit exceeded: 2 > 1"):
        await scoped.execute(_ctx(harness), {"code": code})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["one"]
    assert harness.usage.tool_calls == 1
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]


@pytest.mark.asyncio
async def test_scoped_codemode_global_tool_limit_remains_terminal_when_caught() -> None:
    calls: list[str] = []

    @tool()
    async def count(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    scoped = local_codemode()
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        usage_limits=UsageLimits(max_tool_calls=1),
        tools=[count],
    )
    code = """
count(value='one')
try:
    count(value='two')
except Exception:
    pass
try:
    count(value='three')
except Exception:
    pass
try:
    output('apparently-successful')
except Exception:
    pass
"""

    with pytest.raises(RuntimeError, match="max_tool_calls limit exceeded: 2 > 1"):
        await scoped.execute(_ctx(harness), {"code": code})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["one"]
    assert harness.usage.tool_calls == 2
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_point",
    [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
        HarnessEventType.TOOL_FAILED,
    ],
)
async def test_scoped_codemode_event_failures_are_redacted_and_terminal(
    monkeypatch: pytest.MonkeyPatch, failure_point: HarnessEventType
) -> None:
    backend_secret = f"{failure_point.value}-backend-secret"
    fixed_failure = "Code Mode capability failed"
    calls: list[str] = []

    @tool()
    async def event_target(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        if failure_point == HarnessEventType.TOOL_FAILED:
            raise RuntimeError("handler-secret")
        return UpperOutput(value=input_value.value)

    runner = CatchingRunner(
        [
            worker_task("event_target", value="one"),
            worker_task("event_target", value="two"),
            worker_task("output", "apparently-successful"),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[event_target]
    )
    original_emit = harness.emit

    async def failing_emit(
        event_type: HarnessEventType, payload: dict[str, Any], **kwargs: Any
    ):
        if event_type == failure_point:
            raise RuntimeError(backend_secret)
        return await original_emit(event_type, payload, **kwargs)

    monkeypatch.setattr(harness, "emit", failing_emit)

    with pytest.raises(RuntimeError, match=f"^{fixed_failure}$") as exc:
        await scoped.execute(_ctx(harness), {"code": "unused"})

    events = [event async for event in harness.history()]
    assert runner.errors == [fixed_failure] * 3
    assert calls == (
        [] if failure_point == HarnessEventType.TOOL_REQUESTED else ["one"]
    )
    assert [event.type for event in events] == (
        []
        if failure_point == HarnessEventType.TOOL_REQUESTED
        else [HarnessEventType.TOOL_REQUESTED]
    )
    exposed = str([exc.value, runner.errors, events])
    assert backend_secret not in exposed
    assert "handler-secret" not in exposed


@pytest.mark.asyncio
async def test_scoped_codemode_tool_authored_event_failure_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_secret = "tool-authored-event-backend-secret"
    calls: list[str] = []

    @tool()
    async def event_target(
        context: ToolCallContext, input_value: UpperInput
    ) -> UpperOutput:
        calls.append(input_value.value)
        try:
            await context.emit(HarnessEventType.MESSAGE_ADDED, {"authored": True})
        except RuntimeError:
            pass
        return UpperOutput(value=input_value.value)

    runner = CatchingRunner(
        [
            worker_task("event_target", value="one"),
            worker_task("event_target", value="two"),
            worker_task("output", "apparently-successful"),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[event_target]
    )
    original_emit = harness.emit

    async def failing_emit(
        event_type: HarnessEventType, payload: dict[str, Any], **kwargs: Any
    ):
        if event_type == HarnessEventType.MESSAGE_ADDED:
            raise RuntimeError(backend_secret)
        return await original_emit(event_type, payload, **kwargs)

    monkeypatch.setattr(harness, "emit", failing_emit)

    with pytest.raises(RuntimeError, match="^Code Mode capability failed$") as exc:
        await scoped.execute(_ctx(harness), {"code": "unused"})

    events = [event async for event in harness.history()]
    assert calls == ["one"]
    assert runner.errors == ["Code Mode capability failed"] * 3
    assert [event.type for event in events] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert backend_secret not in str([exc.value, runner.errors, events])


@pytest.mark.asyncio
async def test_scoped_codemode_can_recover_from_ordinary_handler_failure() -> None:
    calls: list[str] = []

    @tool()
    async def recoverable(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        if input_value.value == "fail":
            raise RuntimeError("handler-secret")
        return UpperOutput(value=input_value.value)

    runner = CatchingRunner(
        [
            worker_task("recoverable", value="fail"),
            worker_task("recoverable", value="ok"),
            worker_task("output", "done"),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[recoverable]
    )

    result = await scoped.execute(_ctx(harness), {"code": "unused"})

    events = [event async for event in harness.history()]
    assert result.value == "done"
    assert calls == ["fail", "ok"]
    assert runner.errors == ["Code Mode capability 'recoverable' failed (RuntimeError)"]
    assert [event.type for event in events] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]
    assert "handler-secret" not in str([runner.errors, events])


@pytest.mark.asyncio
async def test_scoped_codemode_unknown_capability_is_terminal() -> None:
    calls: list[str] = []

    @tool()
    async def allowed(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    runner = CatchingRunner(
        [
            worker_task("unknown"),
            worker_task("allowed", value="retry"),
            worker_task("output", "apparently-successful"),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[allowed])

    with pytest.raises(ValueError, match="Unknown Code Mode capability: unknown"):
        await scoped.execute(_ctx(harness), {"code": "unused"})

    assert calls == []
    assert runner.errors == ["Unknown Code Mode capability: unknown"] * 3
    assert [event async for event in harness.history()] == []


@pytest.mark.asyncio
async def test_scoped_codemode_emits_sanitized_nested_events_with_parent_id() -> None:
    @tool()
    async def inspect_value(
        _: AgentHarness, input_value: UpperInput
    ) -> SensitiveOutput:
        return SensitiveOutput(value=input_value.value, secret="result-secret")

    def project(_tool: HarnessTool, output: BaseModel) -> dict[str, str]:
        value = SensitiveOutput.model_validate(output)
        return {"value": value.value, "token": "projected-secret"}

    scoped = local_codemode(utility_from_tool(inspect_value, result_adapter=project))
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        tools=[scoped],
        execution_context={"actor_id": "actor-1", "tenant_id": "tenant-1"},
    )

    await harness._execute_tool_calls(
        [
            HarnessToolCall(
                id="outer-call",
                name="codemode",
                arguments={
                    "code": "inspect_value(value='safe', token='argument-secret')"
                },
            )
        ]
    )

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]
    nested_id = nested[0].payload["call"]["id"]
    assert nested_id == nested[1].payload["call_id"]
    assert all(event.parent_call_id == "outer-call" for event in nested)
    assert all(event.payload["parent_call_id"] == "outer-call" for event in nested)
    assert nested[0].payload["call"]["arguments"] == {
        "type": "object",
        "entries": [
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": {"type": "string", "utf8_bytes": 4},
            },
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": "[REDACTED]",
            },
        ],
    }
    assert nested[1].payload["result"] == {
        "type": "object",
        "entries": [
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": {"type": "string", "utf8_bytes": 4},
            },
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": "[REDACTED]",
            },
        ],
    }
    assert nested[0].payload["execution_context"] == {
        "actor_id": "actor-1",
        "tenant_id": "tenant-1",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        (
            "x" * (codemode_module._EVENT_CONTEXT_MAX_STRING_BYTES + 1),
            "exceeds maximum size",
        ),
        (float("nan"), "must contain finite numbers"),
        (float("inf"), "must contain finite numbers"),
        (float("-inf"), "must contain finite numbers"),
        (
            1 << (codemode_module._EVENT_CONTEXT_MAX_INTEGER_BYTES * 4 + 1),
            "exceeds maximum size",
        ),
        (
            -(1 << (codemode_module._EVENT_CONTEXT_MAX_INTEGER_BYTES * 4 + 1)),
            "exceeds maximum size",
        ),
    ],
)
async def test_scoped_codemode_rejects_unsafe_event_context_before_execution(
    marker: Any, expected: str
) -> None:
    runner = RecordingRunner([worker_task("output", "not-run")])
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        execution_context={"actor_id": marker},
    )

    with pytest.raises(ValueError, match=expected):
        await scoped.execute(_ctx(harness), {"code": "unused"})

    assert runner.requests == []
    assert [event async for event in harness.history()] == []


@pytest.mark.asyncio
async def test_scoped_codemode_enforces_total_event_context_budget() -> None:
    runner = RecordingRunner([worker_task("output", "not-run")])
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        execution_context={
            "actor": "x" * codemode_module._EVENT_CONTEXT_MAX_STRING_BYTES,
            "actor_id": "x" * codemode_module._EVENT_CONTEXT_MAX_STRING_BYTES,
            "tenant": "x" * codemode_module._EVENT_CONTEXT_MAX_STRING_BYTES,
            "tenant_id": "x" * codemode_module._EVENT_CONTEXT_MAX_STRING_BYTES,
            "user_id": 1,
        },
    )

    with pytest.raises(ValueError, match="exceed maximum total size"):
        await scoped.execute(_ctx(harness), {"code": "unused"})

    assert runner.requests == []
    assert [event async for event in harness.history()] == []


def test_scoped_codemode_event_context_keeps_booleans_distinct() -> None:
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        execution_context={"actor": True, "tenant": False},
    )

    assert codemode_module._nested_event_context(harness) == {
        "execution_context": {"actor": True, "tenant": False}
    }


@pytest.mark.asyncio
async def test_scoped_codemode_emits_projected_completion_event() -> None:
    scoped = local_codemode()
    harness = AgentHarness(
        model="test", model_client=UnusedModel(), tools=[scoped, upper]
    )

    await harness._execute_tool_calls(
        [
            HarnessToolCall(
                id="outer-call",
                name="codemode",
                arguments={"code": "upper(value='safe'); output(None)"},
            )
        ]
    )

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
    ]
    assert nested[1].payload["result"] == {
        "type": "object",
        "entries": [
            {
                "key": {"type": "string", "utf8_bytes": 5},
                "value": {"type": "string", "utf8_bytes": 4},
            }
        ],
    }
    assert nested[1].payload["result_bytes"] == len('{"value":"SAFE"}')
    assert nested[1].payload["duration_ms"] >= 0
    assert nested[0].payload["call"]["id"] == nested[1].payload["call_id"]


@pytest.mark.asyncio
async def test_scoped_codemode_never_persists_raw_event_dictionary_keys() -> None:
    class MappingInput(BaseModel):
        payload: dict[str, str]

    @tool()
    async def inspect_mapping(
        _: AgentHarness, _input_value: MappingInput
    ) -> UpperOutput:
        return UpperOutput(value="safe")

    def project(_tool: HarnessTool, _output: BaseModel) -> dict[str, str]:
        return {
            "result-secret-in-key": "visible",
            "password": "sensitive-result-value",
        }

    scoped = local_codemode(utility_from_tool(inspect_mapping, result_adapter=project))
    harness = AgentHarness(model="test", model_client=UnusedModel())

    await scoped.execute(
        _ctx(harness),
        {
            "code": (
                "inspect_mapping(payload={'argument-secret-in-key': 'visible', "
                "'token': 'sensitive-argument-value'}); output(None)"
            )
        },
    )

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    requested_arguments = nested[0].payload["call"]["arguments"]
    completed_result = nested[1].payload["result"]
    persisted = str([requested_arguments, completed_result])

    assert (
        requested_arguments["entries"][0]["value"]["entries"][1]["value"]
        == "[REDACTED]"
    )
    assert completed_result["entries"][1]["value"] == "[REDACTED]"
    assert "argument-secret-in-key" not in persisted
    assert "result-secret-in-key" not in persisted
    assert "token" not in persisted
    assert "password" not in persisted
    assert "sensitive-argument-value" not in persisted
    assert "sensitive-result-value" not in persisted


@pytest.mark.asyncio
async def test_scoped_codemode_records_nested_failure_before_propagating() -> None:
    @tool()
    async def fail(_: AgentHarness, _input_value: UpperInput) -> UpperOutput:
        raise ValueError("secret failure detail")

    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[fail])

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await scoped.execute(_ctx(harness), {"code": "fail(value='safe')"})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert nested[1].payload["result"] == {"error": "ValueError"}
    assert "secret failure detail" not in str(nested)


def _secret_capability(secret: str) -> Callable[..., Any]:
    @tool(name="secret_value")
    async def secret_value(
        _context: ToolCallContext, _input_value: UpperInput
    ) -> UpperOutput:
        return UpperOutput(value="internal")

    def project(_tool: HarnessTool, _output: BaseModel) -> str:
        return secret

    return utility_from_tool(secret_value, result_adapter=project)


async def _assert_reraised_secret_is_redacted(
    scoped: HarnessTool[Any, Any], harness: AgentHarness, secret: str, caplog
) -> None:
    message = await harness._execute_tool_call(
        HarnessToolCall(
            id="outer-call",
            name=scoped.name,
            arguments={
                "code": (
                    "projected = secret_value(value='x')\nraise RuntimeError(projected)"
                )
            },
        )
    )
    events = [event async for event in harness.history()]
    persisted = str([event.payload for event in events])
    outer_failure = next(
        event
        for event in events
        if event.type == HarnessEventType.TOOL_FAILED
        and not event.payload.get("nested")
    )

    assert "Generated code execution failed" in message.content
    assert "Generated code execution failed" in str(outer_failure.payload)
    assert secret not in message.content
    assert secret not in persisted
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_isolated_scoped_codemode_redacts_reraised_projected_secret(
    caplog,
) -> None:
    secret = "isolated-projected-secret"
    scoped = local_codemode(_secret_capability(secret))
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[scoped])
    caplog.set_level(logging.INFO)

    await _assert_reraised_secret_is_redacted(scoped, harness, secret, caplog)


@pytest.mark.asyncio
async def test_remote_scoped_codemode_redacts_reraised_projected_secret(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    secret = "remote-projected-secret"
    caplog.set_level(logging.INFO)
    with tempfile.TemporaryDirectory(prefix="sbx", dir="/tmp") as directory:
        socket = str(Path(directory) / "sandbox.sock")
        monkeypatch.setenv("SANDBOX_SOCKET", socket)
        monkeypatch.setenv("SANDBOX_VERIFY", "false")
        monkeypatch.setenv("SANDBOX_TOKEN", "server-token")
        monkeypatch.setenv("SANDBOX_CALLBACK_WAIT_SECONDS", "15")
        monkeypatch.setattr(codemode_module.settings, "sandbox_socket", socket)
        monkeypatch.setattr(codemode_module.settings, "sandbox_token", "server-token")
        server_task = asyncio.create_task(sandbox_module.run_sandbox_server())
        for _ in range(200):
            if Path(socket).exists():
                break
            await asyncio.sleep(0.01)

        scoped = create_codemode_tool(capabilities=(_secret_capability(secret),))
        harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[scoped])
        try:
            await _assert_reraised_secret_is_redacted(scoped, harness, secret, caplog)
            assert any(
                record.name == "hyperforge_codemode_sandbox"
                and "Generated code execution failed" in record.getMessage()
                for record in caplog.records
            )
        finally:
            server_task.cancel()
            await asyncio.gather(server_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoped_codemode_cancels_pending_nested_callback_on_timeout() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @tool()
    async def wait(_: AgentHarness, _input_value: UpperInput) -> UpperOutput:
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    scoped = local_codemode()
    harness = AgentHarness(
        model="test",
        model_client=UnusedModel(),
        usage_limits=UsageLimits(max_codemode_runtime_seconds=2),
        tools=[wait],
    )

    with pytest.raises(RuntimeError, match="timed out"):
        await scoped.execute(_ctx(harness), {"code": "wait(value='x')"})

    assert started.is_set()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_scoped_codemode_propagates_external_cancellation() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @tool()
    async def wait(_: AgentHarness, _input_value: UpperInput) -> UpperOutput:
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[wait])
    execution = asyncio.create_task(
        scoped.execute(_ctx(harness), {"code": "wait(value='x')"})
    )
    await started.wait()

    execution.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execution

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_scoped_codemode_fails_closed_without_remote_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codemode_module.settings, "sandbox_socket", None)
    scoped = create_codemode_tool(capabilities=())
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="SANDBOX_SOCKET is absent"):
        await scoped.execute(_ctx(harness), {"code": "output(None)"})


@pytest.mark.asyncio
async def test_scoped_codemode_fails_closed_without_remote_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codemode_module.settings, "sandbox_socket", "/unused.sock")
    monkeypatch.setattr(codemode_module.settings, "sandbox_token", None)
    scoped = create_codemode_tool(capabilities=())
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(RuntimeError, match="SANDBOX_TOKEN is absent"):
        await scoped.execute(_ctx(harness), {"code": "output(None)"})


@pytest.mark.asyncio
async def test_scoped_codemode_passes_captured_token_when_settings_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str | None] = {}

    class RemoteRunner:
        def __init__(self, dispatch: CodeModeDispatch) -> None:
            self.dispatch = dispatch

        async def run(self, _request: WorkerExecutionRequest) -> None:
            monkeypatch.setattr(
                codemode_module.settings, "sandbox_token", "replacement-token"
            )
            await self.dispatch(worker_task("output", "ok"))

        def run_when_callbacks_complete(self, _callback: Any) -> bool:
            return False

    def remote(
        _socket: str,
        dispatch: CodeModeDispatch,
        _debug: bool = False,
        *,
        token: str | None = None,
    ) -> RemoteRunner:
        captured["token"] = token
        return RemoteRunner(dispatch)

    monkeypatch.setattr(codemode_module.settings, "sandbox_socket", "/sandbox.sock")
    monkeypatch.setattr(codemode_module.settings, "sandbox_token", "checked-token")
    monkeypatch.setattr(codemode_module.SandboxRunner, "remote", remote)
    scoped = create_codemode_tool(capabilities=())
    harness = AgentHarness(model="test", model_client=UnusedModel())

    result = await scoped.execute(_ctx(harness), {"code": "output('ok')"})

    assert result.value == "ok"
    assert captured == {"token": "checked-token"}
    assert codemode_module.settings.sandbox_token == "replacement-token"


@pytest.mark.asyncio
async def test_scoped_codemode_uses_injected_runner_without_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codemode_module.settings, "sandbox_socket", None)
    monkeypatch.setattr(codemode_module.settings, "sandbox_token", None)
    runner = RecordingRunner(
        [
            worker_task("upper", "hello"),
            worker_task("output", {"done": True}),
        ]
    )
    scoped = create_codemode_tool(
        runner=runner,
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[upper])

    result = await scoped.execute(
        _ctx(harness),
        {"code": "upper('hello'); output({'done': True})", "question": "Q?"},
    )

    assert result.value == {"done": True}
    request = runner.requests[0]
    assert request.code == "upper('hello'); output({'done': True})"
    assert request.question == "Q?"
    assert "upper" in request.function_names["harness"]
    assert "output" in request.function_names["harness"]
    assert "codemode" not in request.function_names["harness"]
    assert ("upper", {"value": "HELLO"}) in runner.results
    assert harness.usage.tool_calls == 1


@pytest.mark.asyncio
async def test_scoped_codemode_output_must_be_called_exactly_once() -> None:
    runner = RecordingRunner(
        [worker_task("output", 1), worker_task("output", 2)],
    )
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(ValueError, match="may only be called once"):
        await scoped.execute(_ctx(harness), {"code": "output(1); output(2)"})


@pytest.mark.asyncio
async def test_scoped_codemode_repeated_output_remains_terminal_when_caught() -> None:
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    code = """
output(1)
try:
    output(2)
except Exception:
    pass
"""

    with pytest.raises(ValueError, match="may only be called once"):
        await scoped.execute(_ctx(harness), {"code": code})


@pytest.mark.asyncio
async def test_scoped_worker_output_serialization_failure_is_terminal() -> None:
    scoped = local_codemode()
    harness = AgentHarness(model="test", model_client=UnusedModel())
    code = """
try:
    output({1, 2})
except Exception:
    pass
output('apparently-successful')
"""

    with pytest.raises(RuntimeError, match="Generated code execution failed"):
        await scoped.execute(_ctx(harness), {"code": code})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_attempt", "expected"),
    [
        ("output()", "output requires a value"),
        ("output('too-large')", "exceeds maximum size"),
        (
            "output({'__model__': 'attacker-controlled'})",
            "reserved '__model__' key",
        ),
    ],
)
async def test_scoped_codemode_invalid_first_output_attempt_remains_terminal(
    first_attempt: str, expected: str
) -> None:
    scoped = local_codemode(limits=CodeModeLimits(max_output_bytes=8))
    harness = AgentHarness(model="test", model_client=UnusedModel())
    code = f"""
try:
    {first_attempt}
except Exception:
    pass
try:
    output(None)
except Exception:
    pass
"""

    with pytest.raises((TypeError, ValueError), match=expected):
        await scoped.execute(_ctx(harness), {"code": code})


@pytest.mark.asyncio
async def test_scoped_codemode_output_requires_a_value() -> None:
    runner = RecordingRunner([worker_task("output")])
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(ValueError, match="output requires a value"):
        await scoped.execute(_ctx(harness), {"code": "output()"})


@pytest.mark.asyncio
async def test_scoped_codemode_requires_output_call() -> None:
    runner = RecordingRunner([])
    scoped = create_codemode_tool(capabilities=(), runner=runner)
    harness = AgentHarness(model="test", model_client=UnusedModel())

    with pytest.raises(ValueError, match="must call output\\(value\\) exactly once"):
        await scoped.execute(_ctx(harness), {"code": "1 + 1"})


@pytest.mark.asyncio
async def test_scoped_codemode_enforces_cumulative_result_limit() -> None:
    calls: list[str] = []

    @tool()
    async def count(_: ToolCallContext, input_value: UpperInput) -> UpperOutput:
        calls.append(input_value.value)
        return UpperOutput(value=input_value.value)

    scoped = local_codemode(
        limits=CodeModeLimits(max_result_bytes=20, max_cumulative_result_bytes=20),
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[count])
    code = """
count(value='hi')
try:
    count(value='ok')
except Exception:
    pass
try:
    count(value='retry')
except Exception:
    pass
try:
    output('apparently-successful')
except Exception:
    pass
"""

    with pytest.raises(RuntimeError, match="cumulative result limit exceeded"):
        await scoped.execute(_ctx(harness), {"code": code})

    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    assert calls == ["hi", "ok"]
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_COMPLETED,
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert nested[-1].payload["result"] == {"error": "RuntimeError"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_cumulative_result_bytes": 0},
        {"max_result_bytes": 1024, "max_cumulative_result_bytes": 512},
    ],
)
def test_scoped_codemode_rejects_inconsistent_result_limits(kwargs: dict):
    with pytest.raises(ValueError, match="max_cumulative_result_bytes"):
        CodeModeLimits(**kwargs)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, float("nan")])
def test_scoped_codemode_rejects_invalid_limits(value: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        CodeModeLimits(max_source_bytes=value)  # type: ignore[arg-type]


def test_codemode_execution_limiter_rejects_invalid_limit() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        CodeModeExecutionLimiter(0)


@pytest.mark.asyncio
async def test_scoped_codemode_concurrency_saturation() -> None:
    started = asyncio.Event()

    @tool()
    async def wait(_: AgentHarness, _input_value: UpperInput) -> UpperOutput:
        started.set()
        await asyncio.Future()

    scoped = local_codemode(
        execution_limiter=CodeModeExecutionLimiter(1),
    )
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[wait])
    first = asyncio.create_task(
        scoped.execute(_ctx(harness), {"code": "wait(value='x')"})
    )
    await started.wait()

    with pytest.raises(RuntimeError, match="concurrency limit reached"):
        await scoped.execute(_ctx(harness), {"code": "output(None)"})

    first.cancel()
    await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoped_codemode_holds_slot_for_non_cooperative_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()
    callback_done = asyncio.Event()

    @tool()
    async def wait(context: ToolCallContext, _input_value: UpperInput) -> UpperOutput:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()
            await context.emit(HarnessEventType.MESSAGE_ADDED, {"tool_authored": True})
            raise
        finally:
            callback_done.set()

    monkeypatch.setattr("hyperforge.codemode.sandbox.CALLBACK_CANCEL_TIMEOUT", 0.01)
    limiter = CodeModeExecutionLimiter(1)
    scoped = local_codemode(execution_limiter=limiter)
    harness = AgentHarness(model="test", model_client=UnusedModel(), tools=[wait])
    harness._turn_id = "originating-turn"
    execution = asyncio.create_task(
        scoped.execute(_ctx(harness), {"code": "wait(value='x')"})
    )
    await started.wait()

    execution.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(execution, timeout=0.5)
    await cancellation_seen.wait()
    with pytest.raises(RuntimeError, match="concurrency limit reached"):
        await scoped.execute(_ctx(harness), {"code": "output(None)"})

    harness._turn_id = "later-turn"
    release.set()
    await asyncio.wait_for(callback_done.wait(), timeout=0.5)
    await asyncio.sleep(0)
    result = await scoped.execute(_ctx(harness), {"code": "output('released')"})
    events = [event async for event in harness.history()]
    nested = [event for event in events if event.payload.get("nested")]
    tool_authored = [event for event in events if event.payload.get("tool_authored")]

    assert result.value == "released"
    assert [event.type for event in nested] == [
        HarnessEventType.TOOL_REQUESTED,
        HarnessEventType.TOOL_FAILED,
    ]
    assert len(tool_authored) == 1
    assert tool_authored[0].parent_call_id == nested[0].payload["call"]["id"]
    assert {event.turn_id for event in [*nested, *tool_authored]} == {
        "originating-turn"
    }
