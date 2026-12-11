import asyncio
import inspect
import json
import keyword
import math
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, NoReturn, Protocol, cast

from pydantic import BaseModel, Field

from hyperforge.codemode import (
    RestrictedPythonTask,
    SandboxMessage,
    SandboxRunner,
    WorkerExecutionRequest,
    encode_protocol_value,
    encode_sandbox_message,
)
from hyperforge.codemode.modules import ALLOWED_GLOBAL_MODULES
from hyperforge.codemode.sandbox import MAX_PACKET_BYTES, settings
from hyperforge.definition import FunctionDefinition

from ..models import HarnessEventType
from ..usage import UsageLimitExceeded
from . import HarnessTool, ToolCallContext

CODEMODE_TOOL_NAME = "codemode"
OUTPUT_FUNCTION_NAME = "output"
PARALLEL_FUNCTION_NAME = "_parallel"
EMIT_STEP_FUNCTION_NAME = "_emit_step"
CODEMODE_USAGE_GUIDANCE = (
    "Execute restricted Python code. The agent's active external tools, including tools enabled "
    "with activate_tools, are functions with the same names; pass arguments as keywords. "
    "Core agent tools such as call_tool are unavailable. "
    "Tool results are JSON data (dicts/lists) matching each tool's output. "
    "Use parallel([call(tool_fn, arg=...), ...]) to run multiple tool/capability calls concurrently. "
    "Use emit_step(title, reason='', value='') to record intermediate workflow steps, and read "
    "workflow_context ('question', 'arguments', 'history', 'rules', 'user_info') for session state. "
    "Supported: assignments, loops, conditionals, indexing, comprehensions, and builtins including len, "
    "range, sum, sorted, min, max, any, all, map, filter, reversed, iter, and next. "
    "Imports and attributes on unapproved objects are unavailable. "
    "Public list, dict, str, and tuple methods and list/dict item assignment are supported. "
    "Augmented assignment to items (x[k] += 1) is unavailable; use x[k] = x[k] + 1. "
    "Private attributes and str.format/format_map are unavailable. "
    "Return the final result by calling output(value) exactly once; do not use print()."
)
DEFAULT_MAX_SOURCE_BYTES = 64 * 1024
DEFAULT_MAX_RESULT_BYTES = 1024 * 1024
DEFAULT_MAX_CUMULATIVE_RESULT_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_OUTPUT_BYTES = 1024 * 1024
DEFAULT_MAX_NESTED_CALLS = 20
DEFAULT_MAX_CONCURRENT_EXECUTIONS = 4
_MAX_WORKFLOW_CONTEXT_BYTES = 512 * 1024
_MAX_STEP_TITLE_BYTES = 512
_MAX_STEP_REASON_BYTES = 4096
_MAX_STEP_VALUE_BYTES = 8192
RESERVED_CAPABILITY_NAMES = frozenset(
    {
        "Any",
        "Chunk",
        "Context",
        "Dict",
        "List",
        "__builtins__",
        "_getitem_",
        "_getiter_",
        "_inplacevar_",
        "_iter_unpack_sequence_",
        "_unpack_sequence_",
        "agent_id",
        "call",
        "codemode",
        "dataclass",
        "emit_step",
        "output",
        "parallel",
        "pdb",
        "print",
        "printed",
        "question",
        *ALLOWED_GLOBAL_MODULES,
        "save",
        "workflow_context",
    }
)
_SENSITIVE_FIELD_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "private_key",
    "privatekey",
    "secret",
    "token",
)
_EVENT_SANITIZE_MAX_NODES = 64
_EVENT_SANITIZE_MAX_ITEMS = 16
_EVENT_SANITIZE_MAX_DEPTH = 6
_EVENT_STRING_CHUNK_CHARS = 4096
_EVENT_CONTEXT_MAX_STRING_BYTES = 1024
_EVENT_CONTEXT_MAX_INTEGER_BYTES = 1024
_EVENT_CONTEXT_MAX_TOTAL_BYTES = 4096
_SOURCE_SIZE_CHUNK_CHARS = 4096
_CAPABILITY_EVENT_FAILURE = "Code Mode capability failed"
_POLICY_CHECK_FAILURE = "Code Mode policy check failed"
type CodeModeDispatch = Callable[[RestrictedPythonTask], Awaitable[Any]]


class _CapabilityEventFailure(RuntimeError):
    pass


class CodemodeInput(BaseModel):
    code: str
    question: str = ""


class CodemodeOutput(BaseModel):
    value: Any = None


class WorkflowOutput(BaseModel):
    """Structured result envelope returned by deterministic or hybrid Code Mode workflows."""

    answer: str = ""
    citations: dict[str, Any] | None = None
    contexts: list[dict[str, Any]] = Field(default_factory=list)
    related_questions: list[str] = Field(default_factory=list)
    visualizations: list[dict[str, Any]] = Field(default_factory=list)
    is_answered: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


def parse_workflow_output(raw_value: Any) -> WorkflowOutput:
    """Normalize a Code Mode `output(...)` value into a `WorkflowOutput` envelope."""
    if isinstance(raw_value, WorkflowOutput):
        return raw_value
    if isinstance(raw_value, str):
        return WorkflowOutput(answer=raw_value)
    if raw_value is None:
        return WorkflowOutput(answer="", is_answered=False)
    if isinstance(raw_value, dict) and "answer" in raw_value:
        known_keys = set(WorkflowOutput.model_fields)
        extra_meta = {k: v for k, v in raw_value.items() if k not in known_keys}
        explicit_meta = raw_value.get("metadata")
        merged_meta = (
            {**extra_meta, **explicit_meta}
            if isinstance(explicit_meta, dict)
            else extra_meta
        )
        payload = {k: v for k, v in raw_value.items() if k in known_keys}
        payload["metadata"] = merged_meta
        return WorkflowOutput.model_validate(payload)
    return WorkflowOutput(
        answer=json.dumps(raw_value, ensure_ascii=False, default=str),
    )


class CodeModeRunner(Protocol):
    """Execute a request and route worker callbacks through dispatch.

    Injected runners are explicitly trusted and own their callback lifecycle.
    The production default uses the remote sandbox, or an isolated local process
    only when ``remote_required=False``.
    """

    async def run(
        self, request: WorkerExecutionRequest, dispatch: CodeModeDispatch
    ) -> Any: ...


@dataclass(frozen=True)
class _CodeModeFunction:
    name: str
    parameters: dict[str, Any]
    execute: Callable[[ToolCallContext, RestrictedPythonTask], Awaitable[Any]]


@dataclass(frozen=True)
class CodeModeLimits:
    max_source_bytes: int = DEFAULT_MAX_SOURCE_BYTES
    max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES
    max_cumulative_result_bytes: int = DEFAULT_MAX_CUMULATIVE_RESULT_BYTES
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_nested_calls: int = DEFAULT_MAX_NESTED_CALLS

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_cumulative_result_bytes < self.max_result_bytes:
            raise ValueError("max_cumulative_result_bytes must be >= max_result_bytes")


class CodeModeExecutionLimiter:
    """Fail-fast admission control shared by one or more Code Mode tools."""

    def __init__(
        self, max_concurrent_executions: int = DEFAULT_MAX_CONCURRENT_EXECUTIONS
    ) -> None:
        if (
            not isinstance(max_concurrent_executions, int)
            or isinstance(max_concurrent_executions, bool)
            or max_concurrent_executions <= 0
        ):
            raise ValueError("max_concurrent_executions must be a positive integer")
        self._max_concurrent_executions = max_concurrent_executions
        self._active = 0
        self._lock = threading.Lock()

    @property
    def max_concurrent_executions(self) -> int:
        return self._max_concurrent_executions

    def acquire(self) -> None:
        with self._lock:
            if self._active >= self.max_concurrent_executions:
                raise RuntimeError(
                    "Code Mode concurrency limit reached: "
                    f"{self._active} >= {self.max_concurrent_executions}"
                )
            self._active += 1

    def release(self) -> None:
        with self._lock:
            self._active -= 1


_process_execution_limiter = CodeModeExecutionLimiter()


def create_codemode_tool(
    *,
    capabilities: Iterable[Callable[..., Any]] = (),
    limits: CodeModeLimits = CodeModeLimits(),
    execution_limiter: CodeModeExecutionLimiter = _process_execution_limiter,
    remote_required: bool | None = True,
    runner: CodeModeRunner | None = None,
    name: str = CODEMODE_TOOL_NAME,
    description: str | None = None,
) -> HarnessTool[CodemodeInput, CodemodeOutput]:
    """Create Code Mode with active agent tools and optional Python utilities.

    Capabilities are trusted host-side sync or async functions, not agent tools.
    Only their signatures are advertised; their results must be JSON worker values.

    ``runner`` defaults to the remote sandbox (or the isolated local process
    when ``remote_required=False``); inject a ``CodeModeRunner`` for
    deterministic tests without any sandbox environment. ``remote_required=None``
    selects remote execution when a sandbox socket is configured, otherwise local.
    """
    capability_map: dict[str, _CodeModeFunction] = {}
    signatures: list[str] = []
    for capability in capabilities:
        if not callable(capability) or isinstance(capability, HarnessTool):
            raise TypeError("capabilities must contain Python functions, not tools")
        capability_name = getattr(capability, "__name__", "")
        _validate_function_name(capability_name)
        if capability_name in capability_map:
            raise ValueError(
                f"Code Mode capability names must be unique: {capability_name}"
            )
        signature = inspect.signature(capability)
        capability_map[capability_name] = _utility_function(capability, signature)
        signatures.append(f"- {capability_name}{signature}")

    async def execute(
        context: ToolCallContext, input_value: CodemodeInput
    ) -> CodemodeOutput:
        harness = context.harness
        turn_id = harness.turn_id
        requires_remote = (
            remote_required
            if remote_required is not None
            else settings.sandbox_socket is not None
        )
        if _utf8_exceeds_limit(input_value.code, limits.max_source_bytes):
            raise ValueError(
                "Code Mode source exceeds maximum size: "
                f"> {limits.max_source_bytes} bytes"
            )
        socket = settings.sandbox_socket if runner is None and requires_remote else None
        sandbox_token = (
            settings.sandbox_token if runner is None and requires_remote else None
        )
        if runner is None and requires_remote:
            if socket is None:
                raise RuntimeError(
                    "Remote Code Mode execution is required but SANDBOX_SOCKET "
                    "is absent"
                )
            if not sandbox_token:
                raise RuntimeError(
                    "Remote Code Mode execution is required but SANDBOX_TOKEN is absent"
                )
        functions = dict(capability_map)
        for active_tool in _codemode_tools(harness):
            _validate_function_name(active_tool.name)
            if active_tool.name in functions:
                raise ValueError(
                    f"Code Mode utility conflicts with active tool: {active_tool.name}"
                )
            functions[active_tool.name] = _active_tool_function(active_tool)
        execution_limiter.acquire()
        return await _execute_scoped_codemode(
            harness,
            input_value,
            functions,
            limits,
            socket,
            sandbox_token,
            execution_limiter,
            runner,
            requires_remote,
            parent_call_id=context.id,
            turn_id=turn_id,
        )

    execute.__name__ = name
    setattr(execute, "_codemode", True)
    tool_description = _codemode_description(signatures, description)

    def describe(harness: Any) -> str:
        return _codemode_description(
            signatures,
            description,
            example_tool=next(
                (tool for tool in _codemode_tools(harness) if not tool.lazy_load),
                None,
            ),
        )

    return HarnessTool(
        name=name,
        handler=execute,
        description=tool_description,
        description_factory=describe,
    )


def _codemode_tools(harness: Any) -> Iterable[HarnessTool[Any, Any]]:
    return (
        active_tool
        for active_tool in harness.iter_tools(include_core=False)
        if not getattr(active_tool.handler, "_codemode", False)
    )


_EXAMPLE_VALUES = {
    "string": '"..."',
    "integer": "1",
    "number": "1.0",
    "boolean": "True",
    "array": "[]",
    "object": "{}",
}


def _tool_example(active_tool: HarnessTool[Any, Any]) -> str:
    parameters = active_tool.parameters
    properties = parameters.get("properties", {})
    arguments = ", ".join(
        f"{name}={_EXAMPLE_VALUES.get(properties.get(name, {}).get('type'), 'None')}"
        for name in parameters.get("required", [])
    )
    return f"result = {active_tool.name}({arguments})\noutput(result)"


def _validate_function_name(name: str) -> None:
    if (
        not name.isascii()
        or not name.isidentifier()
        or keyword.iskeyword(name)
        or name.startswith("_")
    ):
        raise ValueError(
            f"Code Mode capability name {name!r} must be an ASCII public Python identifier"
        )
    if name in RESERVED_CAPABILITY_NAMES:
        raise ValueError(f"Code Mode capability name {name!r} is reserved")


def _active_tool_function(active_tool: HarnessTool[Any, Any]) -> _CodeModeFunction:
    async def execute(context: ToolCallContext, task: RestrictedPythonTask) -> Any:
        arguments = _scoped_tool_arguments(active_tool, task.args, task.keyword_args)
        output = await active_tool.execute(context, arguments)
        return output.model_dump(mode="json")

    return _CodeModeFunction(
        active_tool.name, active_tool.parameters.get("properties", {}), execute
    )


def _utility_function(
    function: Callable[..., Any], signature: inspect.Signature
) -> _CodeModeFunction:
    async def execute(_context: ToolCallContext, task: RestrictedPythonTask) -> Any:
        bound = signature.bind(*task.args, **task.keyword_args)
        result = function(*bound.args, **bound.kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    return _CodeModeFunction(
        getattr(function, "__name__"),
        {name: {} for name in signature.parameters},
        execute,
    )


async def _execute_scoped_codemode(
    harness: Any,
    input_value: CodemodeInput,
    capability_map: dict[str, _CodeModeFunction],
    limits: CodeModeLimits,
    socket: str | None,
    sandbox_token: str | None,
    execution_limiter: CodeModeExecutionLimiter,
    runner: CodeModeRunner | None = None,
    remote_required: bool = True,
    *,
    parent_call_id: str | None = None,
    turn_id: str | None = None,
) -> CodemodeOutput:
    result = CodemodeOutput()
    invocation_state = _InvocationState()
    output_state = _OutputState(invocation_state)
    nested_calls = 0
    cumulative_result_bytes = 0
    try:
        event_context = _nested_event_context(harness)
    except (TypeError, ValueError) as exc:
        invocation_state.latch(exc)
        event_context = {}

    def event_failure() -> Exception:
        error = _CapabilityEventFailure(_CAPABILITY_EVENT_FAILURE)
        invocation_state.latch(error)
        return error

    async def emit_nested(
        event_type: HarnessEventType, payload: dict[str, Any]
    ) -> None:
        try:
            await harness.emit(
                event_type,
                payload,
                parent_call_id=parent_call_id,
                turn_id=turn_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            raise event_failure() from None

    def _reserve_nested_call(capability_name: str) -> _CodeModeFunction:
        nonlocal nested_calls
        invocation_state.raise_if_failed()
        capability = capability_map.get(capability_name)
        if capability is None:
            invocation_state.fail(
                ValueError(f"Unknown Code Mode capability: {capability_name}")
            )
        if nested_calls >= limits.max_nested_calls:
            invocation_state.fail(
                RuntimeError(
                    "Code Mode nested call limit exceeded: "
                    f"{nested_calls + 1} > {limits.max_nested_calls}"
                )
            )
        nested_calls += 1
        harness.usage.tool_calls += 1
        try:
            harness._check_limit("max_tool_calls", harness.usage.tool_calls)
        except UsageLimitExceeded as exc:
            invocation_state.fail(exc)
        except Exception:
            invocation_state.fail(RuntimeError(_POLICY_CHECK_FAILURE))
        return capability

    async def _run_reserved_capability(
        capability: _CodeModeFunction, sub_task: RestrictedPythonTask
    ) -> Any:
        nonlocal cumulative_result_bytes
        call_id = uuid.uuid4().hex
        marker = {
            "codemode": True,
            "nested": True,
            "parent_call_id": parent_call_id,
            **event_context,
        }
        await emit_nested(
            HarnessEventType.TOOL_REQUESTED,
            {
                "call": {
                    "id": call_id,
                    "name": capability.name,
                    "arguments": _sanitize_task_arguments(capability, sub_task),
                },
                **marker,
            },
        )
        started = time.perf_counter()
        try:
            projected = await capability.execute(
                ToolCallContext(
                    harness=harness,
                    name=capability.name,
                    id=call_id,
                    turn_id=turn_id,
                    _emit_failure=event_failure,
                ),
                sub_task,
            )
            invocation_state.raise_if_failed()
            try:
                normalized, result_bytes = _normalize_worker_value(
                    projected,
                    limits.max_result_bytes,
                    f"Code Mode result from {capability.name}",
                )
            except (TypeError, ValueError) as exc:
                invocation_state.latch(exc)
                raise
            try:
                transport_label = f"Code Mode result transport from {capability.name}"
                if remote_required:
                    encode_sandbox_message(
                        SandboxMessage.Response(result=normalized),
                        transport_label,
                        max_bytes=MAX_PACKET_BYTES,
                    )
                else:
                    encode_protocol_value(
                        normalized,
                        transport_label,
                        max_bytes=MAX_PACKET_BYTES,
                    )
            except (TypeError, ValueError) as exc:
                invocation_state.latch(exc)
                raise
            projected_cumulative_bytes = cumulative_result_bytes + result_bytes
            if projected_cumulative_bytes > limits.max_cumulative_result_bytes:
                error = RuntimeError(
                    "Code Mode cumulative result limit exceeded: "
                    f"{projected_cumulative_bytes} > "
                    f"{limits.max_cumulative_result_bytes} bytes"
                )
                invocation_state.latch(error)
                raise error
            cumulative_result_bytes = projected_cumulative_bytes
            sanitized_result = _sanitize_event_value(normalized)
        except BaseException as exc:
            pop_fn = getattr(harness, "pop_call_usage_payload", None)
            usage_extra = pop_fn(call_id) if callable(pop_fn) else {}
            await emit_nested(
                HarnessEventType.TOOL_FAILED,
                {
                    "call_id": call_id,
                    "tool": capability.name,
                    "result": {"error": type(exc).__name__},
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    **usage_extra,
                    **marker,
                },
            )
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, _CapabilityEventFailure):
                raise RuntimeError(_CAPABILITY_EVENT_FAILURE) from None
            raise RuntimeError(
                f"Code Mode capability {capability.name!r} failed "
                f"({type(exc).__name__})"
            ) from None
        else:
            pop_fn = getattr(harness, "pop_call_usage_payload", None)
            usage_extra = pop_fn(call_id) if callable(pop_fn) else {}
            await emit_nested(
                HarnessEventType.TOOL_COMPLETED,
                {
                    "call_id": call_id,
                    "tool": capability.name,
                    "result": sanitized_result,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "result_bytes": result_bytes,
                    **usage_extra,
                    **marker,
                },
            )
            return normalized

    async def _handle_parallel(task: RestrictedPythonTask) -> list[Any]:
        nonlocal nested_calls
        invocation_state.raise_if_failed()
        if (
            len(task.args) != 1
            or task.keyword_args
            or not isinstance(task.args[0], (list, tuple))
        ):
            invocation_state.fail(ValueError("Invalid Code Mode parallel batch"))
        raw_specs = task.args[0]
        if not raw_specs:
            return []
        validated_specs: list[tuple[_CodeModeFunction, RestrictedPythonTask]] = []
        for offset, spec in enumerate(raw_specs, start=1):
            if (
                not isinstance(spec, dict)
                or set(spec.keys()) != {"__call__", "args", "kwargs"}
                or not isinstance(spec["__call__"], str)
                or spec["__call__"]
                in {
                    OUTPUT_FUNCTION_NAME,
                    PARALLEL_FUNCTION_NAME,
                    EMIT_STEP_FUNCTION_NAME,
                }
                or not isinstance(spec["args"], (list, tuple))
                or not isinstance(spec["kwargs"], dict)
            ):
                invocation_state.fail(
                    ValueError("Invalid Code Mode parallel call specification")
                )
            capability = capability_map.get(spec["__call__"])
            if capability is None:
                invocation_state.fail(
                    ValueError(f"Unknown Code Mode capability: {spec['__call__']}")
                )
            if nested_calls + offset > limits.max_nested_calls:
                invocation_state.fail(
                    RuntimeError(
                        "Code Mode nested call limit exceeded: "
                        f"{nested_calls + offset} > {limits.max_nested_calls}"
                    )
                )
            try:
                harness._check_limit(
                    "max_tool_calls", harness.usage.tool_calls + offset
                )
            except UsageLimitExceeded as exc:
                invocation_state.fail(exc)
            except Exception:
                invocation_state.fail(RuntimeError(_POLICY_CHECK_FAILURE))
            validated_specs.append(
                (
                    capability,
                    RestrictedPythonTask(
                        function=spec["__call__"],
                        agent="harness",
                        args=tuple(spec["args"]),
                        keyword_args=dict(spec["kwargs"]),
                    ),
                )
            )

        nested_calls += len(validated_specs)
        harness.usage.tool_calls += len(validated_specs)
        reserved_batch = validated_specs

        outcomes = await asyncio.gather(
            *(_run_reserved_capability(cap, sub) for cap, sub in reserved_batch),
            return_exceptions=True,
        )
        invocation_state.raise_if_failed()
        batch_results: list[Any] = []
        for outcome in outcomes:
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
            batch_results.append(outcome)
        try:
            batch_label = "Code Mode parallel result transport"
            if remote_required:
                encode_sandbox_message(
                    SandboxMessage.Response(result=batch_results),
                    batch_label,
                    max_bytes=MAX_PACKET_BYTES,
                )
            else:
                encode_protocol_value(
                    batch_results,
                    batch_label,
                    max_bytes=MAX_PACKET_BYTES,
                )
        except (TypeError, ValueError) as exc:
            invocation_state.latch(exc)
            raise
        return batch_results

    async def _handle_emit_step(task: RestrictedPythonTask) -> None:
        nonlocal nested_calls
        invocation_state.raise_if_failed()
        if nested_calls >= limits.max_nested_calls:
            invocation_state.fail(
                RuntimeError(
                    "Code Mode nested call limit exceeded: "
                    f"{nested_calls + 1} > {limits.max_nested_calls}"
                )
            )
        nested_calls += 1
        title = task.keyword_args.get("title")
        reason = task.keyword_args.get("reason", "")
        value = task.keyword_args.get("value", "")
        if (
            task.args
            or set(task.keyword_args.keys()) - {"title", "reason", "value"}
            or not isinstance(title, str)
            or not title.strip()
            or not isinstance(reason, str)
            or not isinstance(value, str)
        ):
            invocation_state.fail(ValueError("Invalid Code Mode emit_step arguments"))
        if (
            _utf8_exceeds_limit(title, _MAX_STEP_TITLE_BYTES)
            or _utf8_exceeds_limit(reason, _MAX_STEP_REASON_BYTES)
            or _utf8_exceeds_limit(value, _MAX_STEP_VALUE_BYTES)
        ):
            invocation_state.fail(
                ValueError("Code Mode emit_step field exceeds maximum size")
            )
        await emit_nested(
            HarnessEventType.WORKFLOW_STEP,
            {
                "module": "codemode",
                "title": title,
                "reason": reason,
                "value": value,
                "codemode": True,
                "nested": True,
                "parent_call_id": parent_call_id,
                **event_context,
            },
        )

    async def dispatch(task: RestrictedPythonTask) -> Any:
        if task.function == OUTPUT_FUNCTION_NAME:
            result.value = output_state.record(task, limits.max_output_bytes)
            return None
        if task.agent == "_controller" and task.function == PARALLEL_FUNCTION_NAME:
            return await _handle_parallel(task)
        if task.agent == "_controller" and task.function == EMIT_STEP_FUNCTION_NAME:
            await _handle_emit_step(task)
            return None

        capability = _reserve_nested_call(task.function)
        return await _run_reserved_capability(capability, task)

    sandbox_runner: SandboxRunner | None = None
    try:
        invocation_state.raise_if_failed()
        global_vars = _build_worker_global_vars(harness, input_value, invocation_state)
        if runner is None:
            sandbox_runner = (
                SandboxRunner.remote(cast(str, socket), dispatch, token=sandbox_token)
                if remote_required
                else SandboxRunner.isolated_process(dispatch)
            )
        definitions = {
            capability.name: FunctionDefinition(
                name=capability.name,
                description="",
                parameters=capability.parameters,
            )
            for capability in capability_map.values()
        }
        definitions[OUTPUT_FUNCTION_NAME] = FunctionDefinition(
            name=OUTPUT_FUNCTION_NAME,
            description="Set the value returned by Code Mode.",
            parameters={"value": {}},
        )
        worker_request = WorkerExecutionRequest(
            code=input_value.code,
            question=input_value.question,
            local_vars={},
            global_vars=global_vars,
            function_names={"harness": definitions},
            max_runtime_seconds=harness.usage_limits.max_codemode_runtime_seconds,
            max_memory_bytes=harness.usage_limits.max_codemode_memory_bytes,
            redact_errors=True,
        )
        if runner is not None:
            await runner.run(worker_request, dispatch)
        elif sandbox_runner is not None:
            await sandbox_runner.run(worker_request)
    finally:
        hold = (
            sandbox_runner.run_when_callbacks_complete
            if sandbox_runner is not None
            else None
        )
        if hold is None or not hold(execution_limiter.release):
            execution_limiter.release()
    invocation_state.raise_if_failed()
    if not output_state.called:
        raise ValueError("Code Mode must call output(value) exactly once")
    return result


class _InvocationState:
    def __init__(self) -> None:
        self.violation: tuple[type[Exception], str] | None = None

    def latch(self, exc: Exception) -> None:
        if self.violation is None:
            self.violation = (type(exc), str(exc))

    def fail(self, exc: Exception) -> NoReturn:
        self.latch(exc)
        if self.violation is None:
            raise AssertionError("Code Mode violation was not latched")
        exception_type, message = self.violation
        raise exception_type(message) from None

    def raise_if_failed(self) -> None:
        if self.violation is not None:
            exception_type, message = self.violation
            raise exception_type(message) from None


class _OutputState:
    """Validate output(value) calls: exactly one call, exactly one value."""

    def __init__(self, invocation_state: _InvocationState) -> None:
        self.invocation_state = invocation_state
        self.attempts = 0
        self.called = False

    def record(self, task: RestrictedPythonTask, max_output_bytes: int) -> Any:
        self.attempts += 1
        self.invocation_state.raise_if_failed()
        if self.attempts > 1:
            error = ValueError("output(value) may only be called once")
            self.invocation_state.latch(error)
            raise error
        try:
            value = _output_value(task)
            normalized, _ = _normalize_worker_value(
                value, max_output_bytes, "Code Mode output"
            )
        except (TypeError, ValueError) as exc:
            self.invocation_state.latch(exc)
            raise
        self.called = True
        return normalized


def _output_value(task: RestrictedPythonTask) -> Any:
    if task.args and task.keyword_args:
        raise ValueError("output accepts either a positional or keyword value")
    if len(task.args) > 1:
        raise ValueError("output accepts one value")
    if task.keyword_args.keys() - {"value"}:
        raise ValueError("output accepts only the 'value' keyword")
    if not task.args and "value" not in task.keyword_args:
        raise ValueError("output requires a value")
    return task.args[0] if task.args else task.keyword_args["value"]


def _normalize_worker_value(value: Any, max_bytes: int, label: str) -> tuple[Any, int]:
    try:
        encoded = encode_protocol_value(
            value,
            label,
            max_bytes=max_bytes,
            strict_worker_value=True,
        )
        return json.loads(encoded), len(encoded)
    except TypeError:
        raise
    except (RecursionError, ValueError) as exc:
        if "exceeds maximum size" in str(exc):
            raise ValueError(str(exc)) from exc
        if "reserved '__model__' key" in str(exc):
            raise ValueError(str(exc)) from exc
        raise TypeError(f"{label} is not a serializable worker value") from exc


def _utf8_exceeds_limit(value: str, max_bytes: int) -> bool:
    observed = 0
    for start in range(0, len(value), _SOURCE_SIZE_CHUNK_CHARS):
        observed += len(value[start : start + _SOURCE_SIZE_CHUNK_CHARS].encode("utf-8"))
        if observed > max_bytes:
            return True
    return False


class _EventSanitizer:
    def __init__(self) -> None:
        self.remaining_nodes = _EVENT_SANITIZE_MAX_NODES

    def sanitize(self, value: Any, *, depth: int = 0) -> Any:
        self.remaining_nodes -= 1
        if isinstance(value, dict):
            return self._sanitize_dict(value, depth)
        if isinstance(value, (list, tuple)):
            return self._sanitize_sequence(value, depth)
        if isinstance(value, str):
            return {"type": "string", "utf8_bytes": _utf8_size(value)}
        if isinstance(value, float) and not math.isfinite(value):
            return "<non-finite number>"
        if isinstance(value, (bool, int, float)) or value is None:
            return value
        return {"type": "other"}

    def _sanitize_dict(self, value: dict[Any, Any], depth: int) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        result: dict[str, Any] = {"type": "object", "entries": entries}
        total = len(value)
        if depth >= _EVENT_SANITIZE_MAX_DEPTH:
            if total:
                result["truncated"] = {
                    "reason": "depth_limit",
                    "omitted_entries": total,
                }
            return result

        reason = "item_limit"
        for key, nested in value.items():
            if len(entries) >= _EVENT_SANITIZE_MAX_ITEMS:
                break
            if self.remaining_nodes <= 0:
                reason = "node_budget"
                break
            key_text = _event_key_text(key)
            sensitive = any(
                part in key_text.casefold() for part in _SENSITIVE_FIELD_PARTS
            )
            if sensitive:
                self.remaining_nodes -= 1
                sanitized = "[REDACTED]"
            else:
                sanitized = self.sanitize(nested, depth=depth + 1)
            entries.append(
                {
                    "key": (
                        {"type": "string", "utf8_bytes": _utf8_size(key_text)}
                        if isinstance(key, str)
                        else {"type": "other"}
                    ),
                    "value": sanitized,
                }
            )
        if len(entries) < total:
            result["truncated"] = {
                "reason": reason,
                "omitted_entries": total - len(entries),
            }
        return result

    def _sanitize_sequence(
        self, value: list[Any] | tuple[Any, ...], depth: int
    ) -> dict[str, Any]:
        items: list[Any] = []
        result: dict[str, Any] = {"type": "array", "items": items}
        total = len(value)
        if depth >= _EVENT_SANITIZE_MAX_DEPTH:
            if total:
                result["truncated"] = {
                    "reason": "depth_limit",
                    "omitted_items": total,
                }
            return result

        reason = "item_limit"
        for nested in value:
            if len(items) >= _EVENT_SANITIZE_MAX_ITEMS:
                break
            if self.remaining_nodes <= 0:
                reason = "node_budget"
                break
            items.append(self.sanitize(nested, depth=depth + 1))
        if len(items) < total:
            result["truncated"] = {
                "reason": reason,
                "omitted_items": total - len(items),
            }
        return result


def _sanitize_event_value(value: Any) -> Any:
    return _EventSanitizer().sanitize(value)


def _event_key_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return str(value)
    return ""


def _utf8_size(value: str) -> int:
    return sum(
        len(value[start : start + _EVENT_STRING_CHUNK_CHARS].encode("utf-8"))
        for start in range(0, len(value), _EVENT_STRING_CHUNK_CHARS)
    )


def _sanitize_task_arguments(
    capability: _CodeModeFunction, task: RestrictedPythonTask
) -> Any:
    try:
        arguments = _function_arguments(
            capability.name, capability.parameters, task.args, task.keyword_args
        )
    except ValueError:
        return {"invalid": True}
    return _sanitize_event_value(arguments)


def _nested_event_context(harness: Any) -> dict[str, Any]:
    context: dict[str, str | int | float | bool] = {}
    total_value_bytes = 0
    for key in ("actor", "actor_id", "tenant", "tenant_id", "user_id"):
        value = harness.execution_context.get(key)
        if isinstance(value, str):
            if _utf8_exceeds_limit(value, _EVENT_CONTEXT_MAX_STRING_BYTES):
                raise ValueError(
                    f"Code Mode execution context marker {key!r} exceeds maximum size"
                )
            value_bytes = _utf8_size(value)
            context[key] = value
        elif isinstance(value, bool):
            value_bytes = len(str(value).lower())
            context[key] = value
        elif isinstance(value, int):
            if int.bit_length(value) > _EVENT_CONTEXT_MAX_INTEGER_BYTES * 4:
                raise ValueError(
                    f"Code Mode execution context marker {key!r} exceeds maximum size"
                )
            value_bytes = len(int.__repr__(value))
            if value_bytes > _EVENT_CONTEXT_MAX_INTEGER_BYTES:
                raise ValueError(
                    f"Code Mode execution context marker {key!r} exceeds maximum size"
                )
            context[key] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(
                    "Code Mode execution context markers must contain finite numbers"
                )
            value_bytes = len(json.dumps(value, allow_nan=False))
            context[key] = value
        else:
            continue
        total_value_bytes += value_bytes
        if total_value_bytes > _EVENT_CONTEXT_MAX_TOTAL_BYTES:
            raise ValueError(
                "Code Mode execution context markers exceed maximum total size"
            )
    return {"execution_context": context} if context else {}


def _codemode_description(
    signatures: list[str],
    description: str | None = None,
    *,
    example_tool: HarnessTool[Any, Any] | None = None,
) -> str:
    introduction = CODEMODE_USAGE_GUIDANCE
    if description:
        introduction = f"{description}\n\n{introduction}"
    introduction += (
        "\n\nAvailable Python modules (public attributes only):\n"
        + "\n".join(f"- {name}" for name in ALLOWED_GLOBAL_MODULES)
    )
    introduction += "\nPublic attributes are also available on classes and instances defined by these modules."
    if signatures:
        introduction += "\n\nAvailable utility functions:\n" + "\n".join(signatures)
    example = (
        _tool_example(example_tool)
        if example_tool is not None
        else "x = 1\nx = x * 2\noutput(x)"
    )
    return introduction + f"\n\nExample:\n```python\n{example}\n```"


def _scoped_tool_arguments(
    tool: HarnessTool[Any, Any],
    args: tuple[Any, ...],
    keyword_args: dict[str, Any],
) -> dict[str, Any]:
    return _function_arguments(
        tool.name, tool.parameters.get("properties", {}), args, keyword_args
    )


def _function_arguments(
    name: str,
    parameters: dict[str, Any],
    args: tuple[Any, ...],
    keyword_args: dict[str, Any],
) -> dict[str, Any]:
    if not args:
        return keyword_args
    names = list(parameters)
    if len(args) > len(names):
        raise ValueError(f"Too many positional arguments for {name}")
    arguments = dict(zip(names, args, strict=False))
    duplicates = arguments.keys() & keyword_args.keys()
    if duplicates:
        duplicate = next(iter(duplicates))
        raise ValueError(f"Multiple values for argument {duplicate!r}")
    arguments.update(keyword_args)
    return arguments


def _build_worker_global_vars(
    harness: Any,
    input_value: CodemodeInput,
    invocation_state: _InvocationState,
) -> dict[str, Any]:
    raw_ctx = harness.execution_context.get("workflow_context")
    if raw_ctx is None:
        return {}
    if not isinstance(raw_ctx, dict):
        invocation_state.fail(
            TypeError("execution_context['workflow_context'] must be a dictionary")
        )
    merged = {
        "question": input_value.question or raw_ctx.get("question", ""),
        "arguments": raw_ctx.get("arguments", {}),
        "history": raw_ctx.get("history", []),
        "rules": raw_ctx.get("rules", []),
        "user_info": raw_ctx.get("user_info", {}),
    }
    try:
        normalized, _ = _normalize_worker_value(
            merged,
            _MAX_WORKFLOW_CONTEXT_BYTES,
            "Code Mode workflow_context",
        )
    except (TypeError, ValueError) as exc:
        invocation_state.fail(exc)
    return {"workflow_context": normalized}


# The convenience tool shares the factory's dispatch, limits, and output contract.
# Preserve automatic remote/local selection for the convenience tool; production
# callers should use the factory's fail-closed remote default.
codemode = create_codemode_tool(remote_required=None)


__all__ = [
    "CodeModeDispatch",
    "CodeModeExecutionLimiter",
    "CodeModeLimits",
    "CodeModeRunner",
    "CodemodeInput",
    "CodemodeOutput",
    "RESERVED_CAPABILITY_NAMES",
    "WorkflowOutput",
    "codemode",
    "create_codemode_tool",
    "parse_workflow_output",
]
