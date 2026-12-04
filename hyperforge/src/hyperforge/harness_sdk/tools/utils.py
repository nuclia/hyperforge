from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, cast, get_type_hints

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as validate_json_schema
from pydantic import BaseModel, ValidationError

from hyperforge.models import ExternalUsage
from hyperforge.result_payload import ResultPayloadBudget, inspect_text_blocks

from ..cache import ToolCachePolicy, digest
from ..context import make_context
from ..models import (
    HarnessContextReference,
    HarnessContextType,
    HarnessEvent,
    HarnessEventType,
)
from ..schema import flatten_json_schema

if TYPE_CHECKING:
    from ..harness import AgentHarness

type ToolHandler[InputT: BaseModel, OutputT: BaseModel] = Callable[
    [ToolCallContext, InputT], Awaitable[OutputT]
]
type ContextFactory[OutputT: BaseModel] = Callable[[OutputT], HarnessContextReference]


class _CurrentTurn:
    pass


_CURRENT_TURN = _CurrentTurn()


@dataclass(frozen=True)
class ToolCallContext:
    """Execution context passed to a tool handler.

    Provides the harness along with the identity of the tool call
    currently being executed.
    """

    harness: "AgentHarness"
    name: str
    id: str | None = None
    turn_id: str | None | _CurrentTurn = _CURRENT_TURN
    _emit_failure: Callable[[], Exception] | None = field(
        default=None, repr=False, compare=False
    )

    async def emit(
        self,
        event_type: HarnessEventType,
        payload: dict[str, Any],
        *,
        persist: bool = True,
    ) -> "HarnessEvent":
        """Emit an event attributed to this tool call."""
        try:
            if not isinstance(self.turn_id, _CurrentTurn):
                return await self.harness.emit(
                    event_type,
                    payload,
                    persist=persist,
                    parent_call_id=self.id,
                    turn_id=self.turn_id,
                )
            return await self.harness.emit(
                event_type,
                payload,
                persist=persist,
                parent_call_id=self.id,
            )
        except Exception:
            if self._emit_failure is None:
                raise
            raise self._emit_failure() from None

    def record_usage(
        self,
        *,
        input_tokens: float = 0.0,
        output_tokens: float = 0.0,
        nuclia_input_tokens: float = 0.0,
        nuclia_output_tokens: float = 0.0,
        model_input_tokens: float = 0.0,
        model_output_tokens: float = 0.0,
        external_usage: Sequence[ExternalUsage | dict[str, Any]] = (),
    ) -> None:
        """Record model/Nuclia token usage and external provider costs onto the active harness."""
        record_fn = getattr(self.harness, "record_usage", None)
        if callable(record_fn):
            record_fn(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                nuclia_input_tokens=nuclia_input_tokens,
                nuclia_output_tokens=nuclia_output_tokens,
                model_input_tokens=model_input_tokens,
                model_output_tokens=model_output_tokens,
                external_usage=external_usage,
                call_id=self.id,
            )


@dataclass(frozen=True)
class HarnessTool[InputT: BaseModel, OutputT: BaseModel]:
    name: str
    handler: ToolHandler[InputT, OutputT]
    description: str = ""
    context_type: HarnessContextType = HarnessContextType.TOOL_RESULT
    parameters_schema: dict[str, Any] | None = None
    context_factory: ContextFactory[OutputT] | None = None
    lazy_load: bool = False
    cache_policy: ToolCachePolicy = ToolCachePolicy.NONE
    description_factory: Callable[[AgentHarness], str] | None = None
    payload_budget: ResultPayloadBudget | None = None
    input_model: type[InputT] = field(init=False)
    output_model: type[OutputT] = field(init=False)
    _parameters: dict[str, Any] = field(init=False, repr=False)
    contract_key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        parameters = list(inspect.signature(self.handler).parameters.values())
        if len(parameters) != 2:
            raise TypeError(
                f"Tool handler {self.name!r} must accept context and input parameters"
            )
        globalns = dict(getattr(self.handler, "__globals__", {}))
        globalns.setdefault("AgentHarness", object)
        globalns.setdefault("ToolCallContext", ToolCallContext)
        hints = get_type_hints(self.handler, globalns=globalns)
        input_model = hints.get(parameters[1].name)
        output_model = hints.get("return")
        if not _is_model_type(input_model):
            raise TypeError(
                f"Tool handler {self.name!r} input must be annotated with a Pydantic model"
            )
        if not _is_model_type(output_model):
            raise TypeError(
                f"Tool handler {self.name!r} return must be annotated with a Pydantic model"
            )
        input_model = cast(type[InputT], input_model)
        output_model = cast(type[OutputT], output_model)
        object.__setattr__(self, "input_model", input_model)
        object.__setattr__(self, "output_model", output_model)
        schema = self.parameters_schema or input_model.model_json_schema()
        object.__setattr__(self, "_parameters", flatten_json_schema(schema))
        object.__setattr__(
            self,
            "contract_key",
            digest([self.name, self.description, self._parameters, self.cache_policy]),
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    def __call__(
        self, context: ToolCallContext, input_value: InputT
    ) -> Awaitable[OutputT]:
        return self.handler(context, input_value)

    async def execute(
        self, context: ToolCallContext, arguments: dict[str, Any]
    ) -> OutputT:
        if error := arguments.get("_tool_error"):
            raise ValueError(str(error))
        if self.parameters_schema is not None:
            try:
                validate_json_schema(arguments, self.parameters_schema)
            except JsonSchemaValidationError as exc:
                raise ValueError(
                    f"Invalid {self.name} arguments: {exc.message}"
                ) from exc
        try:
            value = self.input_model.model_validate(arguments)
        except ValidationError as exc:
            raise ValueError(f"Invalid {self.name} arguments: {exc}") from exc
        result = await self.handler(context, value)
        validated = self.output_model.model_validate(result)
        if self.payload_budget is not None:
            _enforce_payload_budget(validated, self.payload_budget)
        return validated

    def context(self, output: OutputT) -> HarnessContextReference:
        if self.context_factory is not None:
            return self.context_factory(output)
        return make_context(self.context_type, output)


def tool(
    name: str | None = None,
    *,
    description: str = "",
    context_type: HarnessContextType = HarnessContextType.TOOL_RESULT,
    parameters_schema: dict[str, Any] | None = None,
    context_factory: ContextFactory[Any] | None = None,
    lazy_load: bool = False,
    cache_policy: ToolCachePolicy = ToolCachePolicy.NONE,
    description_factory: Callable[[AgentHarness], str] | None = None,
    payload_budget: ResultPayloadBudget | None = None,
) -> Callable[[ToolHandler[Any, Any]], HarnessTool[Any, Any]]:
    """Create a harness tool from an annotated async handler."""

    def decorate(handler: ToolHandler[Any, Any]) -> HarnessTool[Any, Any]:
        return HarnessTool(
            name=name or cast(Any, handler).__name__,
            handler=handler,
            description=description,
            context_type=context_type,
            parameters_schema=parameters_schema,
            context_factory=context_factory,
            lazy_load=lazy_load,
            cache_policy=cache_policy,
            description_factory=description_factory,
            payload_budget=payload_budget,
        )

    return decorate


def _enforce_payload_budget(output: BaseModel, budget: ResultPayloadBudget) -> None:
    dumped = output.model_dump(mode="json")
    blocks: list[str] = []
    if isinstance(dumped, dict):
        for item in dumped.values():
            if isinstance(item, list) and item:
                blocks.extend(
                    entry
                    if isinstance(entry, str)
                    else json.dumps(entry, default=str, separators=(",", ":"))
                    for entry in item
                )
    if not blocks:
        blocks = [json.dumps(dumped, default=str, separators=(",", ":"))]
    overflow = inspect_text_blocks(blocks, budget)
    if overflow is not None:
        raise ValueError(overflow.render())


def _is_model_type(value: Any) -> bool:
    return isinstance(value, type) and issubclass(value, BaseModel)


__all__ = [
    "ContextFactory",
    "HarnessTool",
    "ToolCallContext",
    "ToolHandler",
    "tool",
]
