import ast
import os
import re
import sys
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from operator import (
    add,
    and_,
    floordiv,
    lshift,
    matmul,
    mod,
    mul,
    or_,
    pow,
    rshift,
    sub,
    truediv,
    xor,
)
from typing import Any, Dict, List, Optional

from RestrictedPython import compile_restricted
from RestrictedPython.Guards import (
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    safe_builtins,
    safer_getattr_raise,
)

from hyperforge.definition import FunctionDefinition
from hyperforge.models import Chunk, Context

from .model import (
    MAX_PROTOCOL_BYTES,
    RestrictedPythonTask,
    WorkerError,
    decode_protocol_value,
    encode_protocol_value,
)
from .modules import (
    ALLOWED_EXTRA_BUILTINS,
    ALLOWED_GLOBAL_MODULES,
    SAFE_BUILTIN_TYPES,
    WRITABLE_CONTAINER_TYPES,
)

BLOCKED_EXCEPTIONS = {
    "BaseException",
    "GeneratorExit",
    "KeyboardInterrupt",
    "SystemExit",
}
REDACTED_EXECUTION_ERROR = "Generated code execution failed"
# Approved modules import these lazily from C code (e.g. date.strftime -> time),
# which resolves __import__ through the sandbox builtins. Generated code cannot
# reference __import__ directly because RestrictedPython rejects dunder names.
INTERNAL_IMPORTS = frozenset({"time", "_strptime"})


class _OutputDeliveryFailed(RuntimeError):
    pass


def internal_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    if level != 0 or name not in INTERNAL_IMPORTS:
        raise ImportError(f"Import of {name!r} is unavailable")
    return __import__(name, globals, locals, fromlist, level)


_UNBOUND_LOCAL_RE = re.compile(
    r"^(?:cannot access local variable|local variable) '([^']+)' "
    r"(?:where it is not associated with a value|referenced before assignment)$"
)


def _source_name_identifiers(source: str | None) -> frozenset[str]:
    if not source:
        return frozenset()
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return frozenset()
    return frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))


def _extract_missing_name(exc: NameError) -> str | None:
    if isinstance(exc.name, str):
        return exc.name
    if (
        isinstance(exc, UnboundLocalError)
        and len(exc.args) == 1
        and isinstance(exc.args[0], str)
    ):
        match = _UNBOUND_LOCAL_RE.match(exc.args[0])
        if match is not None:
            return match.group(1)
    return None


def redacted_error(
    exc: BaseException,
    *,
    compiling: bool = False,
    source: str | None = None,
) -> str:
    """Describe a generated-code failure without exposing runtime data.

    Compile errors only reflect the submitted source, so their message is kept.
    For NameError (and UnboundLocalError), the missing identifier is included
    only when it appears literally as a name in the submitted source.
    Other runtime messages may contain tool results and are reduced to the builtin type.
    """
    if compiling and isinstance(exc, SyntaxError):
        detail = exc.msg if isinstance(exc.msg, str) else "; ".join(exc.msg)
        return f"{REDACTED_EXECUTION_ERROR}: {detail}"
    exc_type = type(exc)
    if exc_type.__module__ == "builtins":
        if isinstance(exc, NameError):
            missing_name = _extract_missing_name(exc)
            if (
                missing_name is not None
                and missing_name.isidentifier()
                and missing_name in _source_name_identifiers(source)
            ):
                return (
                    f"{REDACTED_EXECUTION_ERROR} ({exc_type.__name__}: {missing_name})"
                )
        return f"{REDACTED_EXECUTION_ERROR} ({exc_type.__name__})"
    return REDACTED_EXECUTION_ERROR


def guarded_module_attribute(obj: Any, name: str) -> Any:
    """Allow safe public attributes on approved modules and container types."""
    if name.startswith("_"):
        raise AttributeError("Object attributes are unavailable")
    if not any(obj is module for module in ALLOWED_GLOBAL_MODULES.values()):
        obj_type = obj if isinstance(obj, type) else type(obj)
        if (
            obj_type not in SAFE_BUILTIN_TYPES
            and obj_type.__module__ not in ALLOWED_GLOBAL_MODULES
        ):
            raise AttributeError("Object attributes are unavailable")
    return safer_getattr_raise(obj, name)


def guarded_container_write(obj: Any) -> Any:
    """Allow item assignment/deletion on plain lists and dictionaries only."""
    if type(obj) not in WRITABLE_CONTAINER_TYPES:
        raise TypeError("Only list and dict items may be modified")
    return obj


def _set_memory_limit(max_memory_bytes: int | None) -> None:
    if max_memory_bytes is None or sys.platform == "darwin":
        return
    try:
        import resource

        with open("/proc/self/statm", encoding="ascii") as statm:
            current_virtual_bytes = int(statm.read().split()[0]) * os.sysconf(
                "SC_PAGE_SIZE"
            )
        address_space_limit = current_virtual_bytes + max_memory_bytes
        resource.setrlimit(
            resource.RLIMIT_AS,
            (address_space_limit, address_space_limit),
        )
    except (ImportError, OSError, ValueError, IndexError) as exc:
        raise RuntimeError("Codemode memory limits are unavailable") from exc


def _harden_process(max_memory_bytes: int | None) -> None:
    os.environ.clear()
    os.umask(0o077)
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass

    if sys.platform.startswith("linux"):
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise RuntimeError("Unable to disable worker privilege escalation")
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE

    _set_memory_limit(max_memory_bytes)


def guarded_inplace(operator: str, left: Any, right: Any) -> Any:
    operations = {
        "+=": add,
        "-=": sub,
        "*=": mul,
        "/=": truediv,
        "//=": floordiv,
        "%=": mod,
        "**=": pow,
        "<<=": lshift,
        ">>=": rshift,
        "&=": and_,
        "^=": xor,
        "|=": or_,
        "@=": matmul,
    }
    operation = operations.get(operator)
    if operation is None:
        raise ValueError(f"Unsupported inplace operator: {operator}")
    return operation(left, right)


class PythonAgentWorker:
    context: Optional[Context] = None

    def __init__(
        self, pipe: Connection, debug: bool = False, json_protocol: bool = True
    ):
        self.pipe = pipe
        self.functions_agent_id: Dict[str, List[str]] = {}
        self._callable_names: Dict[int, str] = {}
        self._harness_functions = False
        self.debug = debug
        self.json_protocol = json_protocol
        self._redact_errors = False
        self._output_attempted = False
        self._output_send_failed = False

    def _process_question_context_sync(
        self,
        code: str,
        question: str,
        local_vars: Dict[str, Any],
        global_vars: Dict[str, Any],
        function_names: Dict[str, Dict[str, FunctionDefinition]],
        max_memory_bytes: int | None = None,
        redact_errors: bool = False,
    ):
        self._redact_errors = redact_errors
        self._harness_functions = redact_errors and set(function_names) == {"harness"}
        self._output_attempted = False
        self._output_send_failed = False
        self._callable_names.clear()
        compiling = False
        try:
            _harden_process(max_memory_bytes)
            for agent, functions in function_names.items():
                for function in functions:
                    if function in global_vars:
                        self.functions_agent_id[function].append(agent)
                    else:
                        stub = partial(self.valid_functions_call, function)
                        global_vars[function] = stub
                        self._callable_names[id(stub)] = function
                        self.functions_agent_id[function] = [agent]

            compiling = True
            byte_code = compile_restricted(code, filename="<inline code>", mode="exec")
            compiling = False
            harness_globals: Dict[str, Any] = {}
            if self._harness_functions:
                existing_ctx = global_vars.get("agent_context")
                default_ctx = {
                    "question": question,
                    "arguments": {},
                    "history": [],
                    "rules": [],
                    "user_info": {},
                }
                if isinstance(existing_ctx, dict):
                    default_ctx.update(existing_ctx)
                harness_globals = {
                    "call": self.make_call_spec,
                    "parallel": self.parallel,
                    "emit_step": self.emit_step,
                    "agent_context": default_ctx,
                    "workflow_context": default_ctx,
                }
            global_vars.update(
                {
                    "__builtins__": {
                        **{
                            name: value
                            for name, value in safe_builtins.items()
                            if name not in BLOCKED_EXCEPTIONS
                        },
                        **ALLOWED_EXTRA_BUILTINS,
                        "__import__": internal_import,
                        **{value.__name__: value for value in SAFE_BUILTIN_TYPES},
                    },
                    "_getitem_": lambda obj, index: obj[index],
                    "_getattr_": guarded_module_attribute,
                    "_write_": guarded_container_write,
                    "_getiter_": iter,
                    "_inplacevar_": guarded_inplace,
                    "dataclass": dataclass,
                    "Chunk": Chunk,
                    "Context": Context,
                    "List": List,
                    "Any": Any,
                    "Dict": Dict,
                    "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
                    "_unpack_sequence_": guarded_unpack_sequence,
                    "save": self.save,
                    "question": question,
                    **ALLOWED_GLOBAL_MODULES,
                    **harness_globals,
                }
            )
            if self.debug:
                global_vars["pdb"] = __import__("pdb")
            exec(byte_code, global_vars, local_vars)
            if self._output_attempted and self._output_send_failed:
                raise _OutputDeliveryFailed(REDACTED_EXECUTION_ERROR)
        except BaseException as exc:
            error = (
                redacted_error(exc, compiling=compiling, source=code)
                if redact_errors
                else str(exc)
            )
            task = RestrictedPythonTask(
                function="_error",
                agent="_controller",
                args=(error,),
                keyword_args={},
            )
            if redact_errors:
                self._send_or_close(task)
            else:
                self._send(task)
        finally:
            task = RestrictedPythonTask(
                function="_close",
                agent="_controller",
                args=(None,),
                keyword_args={},
            )
            if redact_errors:
                self._send_or_close(task)
            else:
                self._send(task)

    def _send_or_close(self, task: RestrictedPythonTask) -> None:
        try:
            self._send(task)
        except BaseException:
            try:
                self.pipe.close()
            except BaseException:
                pass

    def make_call_spec(self, target: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if isinstance(target, str):
            fn_name = target
        else:
            fn_name = self._callable_names.get(id(target), "")
        if not fn_name or fn_name == "output":
            raise ValueError(
                "call() requires an active Code Mode tool or capability function"
            )
        return {
            "__call__": fn_name,
            "args": list(args),
            "kwargs": dict(kwargs),
        }

    def parallel(self, calls: Any) -> List[Any]:
        items = list(calls)
        if not items:
            return []
        validated: List[Dict[str, Any]] = []
        for spec in items:
            if (
                not isinstance(spec, dict)
                or set(spec.keys()) != {"__call__", "args", "kwargs"}
                or not isinstance(spec["__call__"], str)
                or not spec["__call__"]
                or spec["__call__"] == "output"
                or not isinstance(spec["args"], (list, tuple))
                or not isinstance(spec["kwargs"], dict)
            ):
                raise ValueError(
                    "parallel() items must be created with call(fn, *args, **kwargs)"
                )
            validated.append(
                {
                    "__call__": spec["__call__"],
                    "args": list(spec["args"]),
                    "kwargs": dict(spec["kwargs"]),
                }
            )
        self._send(
            RestrictedPythonTask(
                function="_parallel",
                agent="_controller",
                args=(tuple(validated),),
                keyword_args={},
            )
        )
        return self._receive()

    def emit_step(self, title: str, reason: str = "", value: str = "") -> None:
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(reason, str)
            or not isinstance(value, str)
        ):
            raise ValueError(
                "emit_step(title, reason='', value='') requires string arguments and a non-empty title"
            )
        self._send(
            RestrictedPythonTask(
                function="_emit_step",
                agent="_controller",
                args=(),
                keyword_args={
                    "title": title,
                    "reason": reason,
                    "value": value,
                },
            )
        )
        self._receive()

    def save(
        self,
        contexts: List[Context] | None = None,
        resolved: bool = True,
        missing: list[str] | None = None,
        question: str = "",
        final_answer: Optional[str] = None,
    ):
        self._send(
            RestrictedPythonTask(
                function="save",
                agent="_controller",
                args=(None,),
                keyword_args={
                    "contexts": contexts or [],
                    "resolved": resolved,
                    "missing": missing or [],
                    "question": question,
                    "final_answer": final_answer,
                },
            )
        )
        return self._receive()

    def valid_functions_call(
        self, function_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        # Harness function arguments must pass through unchanged. Legacy published
        # agent calls still use agent_id to select the callback destination.
        agent_id = (
            "harness" if self._harness_functions else kwargs.pop("agent_id", None)
        )
        if agent_id is not None:
            if agent_id not in self.functions_agent_id.get(function_name, []):
                raise ValueError(
                    f"Agent ID ({agent_id}) not authorized for this function {function_name}"
                )
        else:
            agents = self.functions_agent_id.get(function_name, [])
            if not agents:
                raise ValueError(f"No agent found for function {function_name}")
            if len(agents) > 1:
                raise ValueError(
                    f"Multiple agents found for function {function_name}: {agents}, "
                    "please specify agent_id"
                )
            agent_id = agents[0]

        task = RestrictedPythonTask(
            function=function_name,
            agent=agent_id,
            args=args,
            keyword_args=kwargs,
        )
        output_attempt = self._redact_errors and function_name == "output"
        if output_attempt:
            self._output_attempted = True
        try:
            self._send(task)
        except BaseException:
            if output_attempt:
                self._output_send_failed = True
            raise
        return self._receive()

    def _send(self, task: RestrictedPythonTask) -> None:
        if self.json_protocol:
            self.pipe.send_bytes(
                encode_protocol_value(
                    task, "Local sandbox request", max_bytes=MAX_PROTOCOL_BYTES
                )
            )
        else:
            self.pipe.send(task)

    def _receive(self) -> Any:
        if self.json_protocol:
            result = decode_protocol_value(
                self.pipe.recv_bytes(MAX_PROTOCOL_BYTES), "Local sandbox response"
            )
        else:
            result = self.pipe.recv()
        if isinstance(result, WorkerError):
            raise RuntimeError(result.error)
        return result
