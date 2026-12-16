from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from hyperforge.models import ExternalUsage

DEFAULT_CODEMODE_RUNTIME_SECONDS = 30.0
DEFAULT_CODEMODE_MEMORY_BYTES = 512 * 1024 * 1024


def aggregate_external_usage(
    items: Iterable[ExternalUsage | dict[str, Any]],
) -> list[ExternalUsage]:
    """Merge external usage entries by `(operation, provider, model)` preserving order."""
    buckets: dict[tuple[str, str, str], ExternalUsage] = {}
    for raw in items:
        entry = (
            raw if isinstance(raw, ExternalUsage) else ExternalUsage.model_validate(raw)
        )
        key = (entry.operation.value, entry.provider, entry.model)
        existing = buckets.get(key)
        if existing is None:
            buckets[key] = entry.model_copy(deep=True)
        else:
            buckets[key] = existing.model_copy(
                update={
                    "input_tokens": existing.input_tokens + entry.input_tokens,
                    "output_tokens": existing.output_tokens + entry.output_tokens,
                    "image": existing.image + entry.image,
                    "requests": existing.requests + entry.requests,
                }
            )
    return list(buckets.values())


@dataclass(frozen=True)
class UsageLimits:
    max_tool_calls: int | None = None
    max_turns: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_time: float | None = None
    max_spawn_depth: int = 1
    max_concurrent_agents: int = 4
    max_codemode_runtime_seconds: float = DEFAULT_CODEMODE_RUNTIME_SECONDS
    max_codemode_memory_bytes: int = DEFAULT_CODEMODE_MEMORY_BYTES

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value is not None and value <= 0 and name != "max_spawn_depth":
                raise ValueError(f"{name} must be greater than zero")
        if self.max_spawn_depth < 0:
            raise ValueError("max_spawn_depth must be non-negative")


@dataclass
class HarnessUsage:
    tool_calls: int = 0
    turns: int = 0
    input_tokens: float = 0
    output_tokens: float = 0
    nuclia_input_tokens: float = 0
    nuclia_output_tokens: float = 0
    model_input_tokens: float = 0
    model_output_tokens: float = 0
    external_usage: list[ExternalUsage] = field(default_factory=list)

    def record_model_usage(
        self,
        *,
        input_tokens: float = 0.0,
        output_tokens: float = 0.0,
        nuclia_input_tokens: float = 0.0,
        nuclia_output_tokens: float = 0.0,
        model_input_tokens: float = 0.0,
        model_output_tokens: float = 0.0,
    ) -> None:
        effective_input = input_tokens if input_tokens > 0.0 else model_input_tokens
        effective_output = output_tokens if output_tokens > 0.0 else model_output_tokens
        self.input_tokens += effective_input
        self.output_tokens += effective_output
        self.nuclia_input_tokens += nuclia_input_tokens
        self.nuclia_output_tokens += nuclia_output_tokens
        self.model_input_tokens += model_input_tokens
        self.model_output_tokens += model_output_tokens

    def record_external_usage(
        self, items: Iterable[ExternalUsage | dict[str, Any]]
    ) -> None:
        for raw in items:
            entry = (
                raw.model_copy(deep=True)
                if isinstance(raw, ExternalUsage)
                else ExternalUsage.model_validate(raw)
            )
            self.external_usage.append(entry)

    def aggregated_external_usage(self) -> list[ExternalUsage]:
        return aggregate_external_usage(self.external_usage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_calls": self.tool_calls,
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "nuclia_input_tokens": self.nuclia_input_tokens,
            "nuclia_output_tokens": self.nuclia_output_tokens,
            "model_input_tokens": self.model_input_tokens,
            "model_output_tokens": self.model_output_tokens,
            "external_usage": [
                item.model_dump(mode="json")
                for item in self.aggregated_external_usage()
            ],
        }


class UsageLimitExceeded(RuntimeError):
    pass
