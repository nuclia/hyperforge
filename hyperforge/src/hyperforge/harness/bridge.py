from __future__ import annotations

import json
import time
from typing import Any

from hyperforge.harness.turn import InteractionChannel, TurnRequest, TurnResult
from hyperforge.harness_sdk import (
    AgentHarness,
    HarnessEvent,
    HarnessEventType,
    aggregate_external_usage,
)
from hyperforge.interaction import (
    AragAnswer,
    Feedback,
    OAuthAuthenticateURL,
    StreamingChunk,
)
from hyperforge.models import (
    Answer,
    AnswerCitations,
    Chunk,
    Context,
    ExternalUsage,
    Image,
    Step,
    Visualization,
)


def _parse_external_usage(raw: Any) -> list[ExternalUsage] | None:
    if not isinstance(raw, list) or not raw:
        return None
    parsed: list[ExternalUsage] = []
    for item in raw:
        if isinstance(item, ExternalUsage):
            parsed.append(item)
        elif isinstance(item, dict):
            parsed.append(ExternalUsage.model_validate(item))
    return aggregate_external_usage(parsed) if parsed else None


class HarnessEventBridge:
    """Translate live `AgentHarness` events onto `InteractionChannel` and `TurnResult`."""

    def __init__(
        self,
        harness: AgentHarness,
        request: TurnRequest | None = None,
        channel: InteractionChannel | None = None,
        *,
        flow_id: str = "harness",
    ) -> None:
        self.harness = harness
        self.request = request or TurnRequest(
            question="", session_id=harness.conversation_id
        )
        self.channel = channel or InteractionChannel()
        self.flow_id = flow_id
        self.result = TurnResult(
            question_id=self.request.question_id,
            question=self.request.question,
        )
        self._tool_starts: dict[str, tuple[str, float]] = {}
        self._llm_starts: dict[str, float] = {}
        self._tool_emitted_step: set[str] = set()
        self.final_text = ""
        self.final_citations: AnswerCitations | None = None
        self.final_visualizations: list[Visualization] = []
        self.rich_answer: dict[str, Any] | None = None
        self.usage_summary: dict[str, Any] | None = None

    async def _add_step(
        self,
        *,
        step_module: str,
        step_title: str,
        step_agent_path: str,
        timeit: float,
        input_nuclia_tokens: float | None = None,
        output_nuclia_tokens: float | None = None,
        step_value: str | None = None,
        step_reason: str | None = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
        external_usage: list[ExternalUsage] | None = None,
    ) -> None:
        new_step = Step(
            original_question_uuid=self.request.question_id,
            actual_question_uuid=self.request.question_id,
            module=step_module,
            title=step_title,
            agent_path=step_agent_path,
            value=step_value,
            reason=step_reason,
            timeit=timeit,
            input_nuclia_tokens=input_nuclia_tokens,
            output_nuclia_tokens=output_nuclia_tokens,
            error=error,
            metadata=metadata,
            external_usage=external_usage,
        )
        self.result.steps.append(new_step)
        await self.channel.send_answer(AragAnswer(step=new_step))

    async def _save_context(self, context: Context) -> None:
        self.result.contexts.append(context)
        if context.image_urls:
            existing_urls = {
                url.split("?eph-token")[0] for url in self.result.final_answer_urls
            }
            new_urls = [
                url
                for url in context.image_urls
                if url.split("?eph-token")[0] not in existing_urls
            ]
            self.result.final_answer_urls.extend(new_urls)
        await self.channel.send_answer(AragAnswer(context=context))

    def _add_future_questions(self, questions: list[Any]) -> None:
        for item in questions:
            if (
                isinstance(item, str)
                and item
                and item not in self.result.future_questions
            ):
                self.result.future_questions.append(item)

    async def handle_event(self, event: HarnessEvent) -> None:
        is_root = event.agent_id == self.harness.agent_id
        event_type = event.type

        if event_type == HarnessEventType.TEXT_DELTA and is_root:
            await self.channel.emit_streaming_chunk(
                StreamingChunk(text=str(event.payload.get("text", "")))
            )
            return

        if event_type == HarnessEventType.REASONING_DELTA and is_root:
            await self.channel.emit_streaming_chunk(
                StreamingChunk(text=str(event.payload.get("text", ""))),
                reasoning=True,
            )
            return

        if event_type == HarnessEventType.FEEDBACK_REQUESTED and is_root:
            response = await self.channel.send_feedback(
                Feedback(
                    request_id=str(event.payload["request_id"]),
                    question=str(event.payload["question"]),
                    module=str(event.payload.get("module", "harness")),
                    agent_id=self.request.agent_id,
                    data=event.payload.get("data", {}),
                    timeout_ms=int(event.payload.get("timeout_ms", 60_000)),
                    response_schema=event.payload.get("response_schema", {}),
                    get_credentials=event.payload.get("get_credentials"),
                    credentials=event.payload.get("credentials"),
                )
            )
            if response is not None:
                await self.harness.respond_feedback(
                    str(event.payload["request_id"]), response.response
                )
            return

        if event_type == HarnessEventType.OAUTH_REQUESTED and is_root:
            oauth_url = event.payload.get("oauth_url")
            if isinstance(oauth_url, str) and oauth_url:
                await self.channel.send_oauth(OAuthAuthenticateURL(oauth_url=oauth_url))
            return

        if event_type == HarnessEventType.LLM_STARTED:
            llm_call_id = event.payload.get("call_id")
            if isinstance(llm_call_id, str) and llm_call_id:
                self._llm_starts[llm_call_id] = time.monotonic()
            return

        if event_type in {HarnessEventType.LLM_COMPLETED, HarnessEventType.LLM_FAILED}:
            llm_call_id = str(event.payload.get("call_id", ""))
            started_at = self._llm_starts.pop(llm_call_id, None)
            elapsed = time.monotonic() - started_at if started_at is not None else 0.0
            model_name = str(event.payload.get("model") or self.harness.model)
            await self._add_step(
                step_module="harness_llm",
                step_title=(
                    f"LLM: {model_name}"
                    if event_type == HarnessEventType.LLM_COMPLETED
                    else f"LLM failed: {model_name}"
                ),
                step_agent_path="/harness/llm",
                timeit=elapsed,
                input_nuclia_tokens=float(
                    event.payload.get("nuclia_input_tokens", 0.0)
                ),
                output_nuclia_tokens=float(
                    event.payload.get("nuclia_output_tokens", 0.0)
                ),
                step_value=str(event.payload.get("text") or ""),
                step_reason=(
                    str(event.payload["reasoning"])
                    if event.payload.get("reasoning")
                    else None
                ),
                error=(
                    str(event.payload["error"])
                    if event.payload.get("error") is not None
                    else None
                ),
                metadata={
                    "model": model_name,
                    "input_tokens": float(event.payload.get("input_tokens", 0.0)),
                    "output_tokens": float(event.payload.get("output_tokens", 0.0)),
                    "model_input_tokens": float(
                        event.payload.get("model_input_tokens", 0.0)
                    ),
                    "model_output_tokens": float(
                        event.payload.get("model_output_tokens", 0.0)
                    ),
                },
            )
            return

        if event_type == HarnessEventType.TOOL_REQUESTED:
            call = event.payload.get("call")
            if isinstance(call, dict):
                call_id = call.get("id")
                tool_name = call.get("name")
                if isinstance(call_id, str) and isinstance(tool_name, str):
                    self._tool_starts[call_id] = (tool_name, time.monotonic())
            return

        if event_type == HarnessEventType.TOOL_COMPLETED:
            await self._record_tool_completed(event)
            return

        if event_type == HarnessEventType.TOOL_FAILED:
            await self._record_tool_failed(event)
            return

        if event_type == HarnessEventType.SKILLS_LOADED and is_root:
            names = event.payload.get("names", [])
            if isinstance(names, list) and names:
                await self._add_step(
                    step_module="harness",
                    step_title="Skills loaded",
                    step_agent_path="/harness/skills",
                    timeit=0.0,
                    step_value=", ".join(str(item) for item in names),
                )
            return

        if event_type == HarnessEventType.PROCEDURAL_GUIDANCE and is_root:
            status = str(event.payload.get("status", "completed"))
            active_node = event.payload.get("active_node")
            await self._add_step(
                step_module="procedural",
                step_title=f"Procedural guidance ({active_node or 'full'})",
                step_agent_path="/harness/procedural",
                timeit=float(event.payload.get("latency_seconds", 0.0)),
                input_nuclia_tokens=float(
                    event.payload.get("nuclia_input_tokens", 0.0)
                ),
                output_nuclia_tokens=float(
                    event.payload.get("nuclia_output_tokens", 0.0)
                ),
                step_value=str(event.payload.get("text", "")),
                step_reason=f"status={status}",
                error=(
                    str(event.payload["error"])
                    if event.payload.get("error") is not None
                    else None
                ),
            )
            return

        if event_type == HarnessEventType.WORKFLOW_STEP:
            if event.parent_call_id and event.parent_call_id in self._tool_starts:
                self._tool_emitted_step.add(event.parent_call_id)
            else:
                for active_call_id in self._tool_starts:
                    self._tool_emitted_step.add(active_call_id)
            raw_related = event.payload.get("related_questions")
            if isinstance(raw_related, list):
                self._add_future_questions(raw_related)
            await self._add_step(
                step_module=str(event.payload.get("module", "workflow")),
                step_title=str(event.payload.get("title", "Workflow step")),
                step_agent_path=str(
                    event.payload.get("agent_path", "/harness/workflow")
                ),
                timeit=float(event.payload.get("timeit", 0.0)),
                input_nuclia_tokens=(
                    float(event.payload["input_nuclia_tokens"])
                    if event.payload.get("input_nuclia_tokens") is not None
                    else None
                ),
                output_nuclia_tokens=(
                    float(event.payload["output_nuclia_tokens"])
                    if event.payload.get("output_nuclia_tokens") is not None
                    else None
                ),
                step_value=(
                    str(event.payload["value"])
                    if event.payload.get("value") is not None
                    else None
                ),
                step_reason=(
                    str(event.payload["reason"])
                    if event.payload.get("reason") is not None
                    else None
                ),
                error=(
                    str(event.payload["error"])
                    if event.payload.get("error") is not None
                    else None
                ),
                external_usage=_parse_external_usage(
                    event.payload.get("external_usage")
                ),
            )
            return

        if event_type == HarnessEventType.TURN_COMPLETED and is_root:
            self.final_text = str(event.payload.get("text", ""))
            self.result.is_answered = bool(
                event.payload.get("is_answered", bool(self.final_text))
            )
            raw_usage = event.payload.get("usage")
            if isinstance(raw_usage, dict):
                self.usage_summary = raw_usage
                self.result.usage = raw_usage
            raw_citations = event.payload.get("citations")
            if isinstance(raw_citations, dict):
                self.final_citations = AnswerCitations.model_validate(raw_citations)
            raw_contexts = event.payload.get("contexts")
            if isinstance(raw_contexts, list):
                await self._extract_contexts({"contexts": raw_contexts})
            raw_related = event.payload.get("related_questions")
            if isinstance(raw_related, list):
                self._add_future_questions(raw_related)
            raw_visualizations = event.payload.get("visualizations")
            if isinstance(raw_visualizations, list):
                self.final_visualizations = [
                    Visualization.model_validate(item)
                    for item in raw_visualizations
                    if isinstance(item, dict)
                ]
            raw_meta = event.payload.get("metadata")
            if isinstance(raw_meta, dict) and isinstance(
                raw_meta.get("rich_answer"), dict
            ):
                self.rich_answer = raw_meta["rich_answer"]

    async def finalize(self) -> TurnResult:
        self.usage_summary = self.harness.usage.to_dict()
        self.result.usage = self.usage_summary
        await self.channel.emit_streaming_chunk(StreamingChunk(text="", last=True))
        primary_vis = (
            self.final_visualizations[0] if self.final_visualizations else None
        )
        rich_kwargs: dict[str, Any] = {}
        if self.rich_answer is not None:
            rich_kwargs["chunks"] = [
                Chunk.model_validate(c)
                for c in (self.rich_answer.get("chunks") or [])
                if isinstance(c, dict)
            ]
            rich_kwargs["structured"] = list(self.rich_answer.get("structured") or [])
            rich_kwargs["images"] = {
                k: Image.model_validate(v)
                for k, v in (self.rich_answer.get("images") or {}).items()
                if isinstance(v, dict)
            }
            rich_kwargs["image_urls"] = list(self.rich_answer.get("image_urls") or [])

        answer_obj = Answer(
            answer=self.final_text,
            module="harness",
            agent_path="/harness",
            original_question_uuid=self.request.question_id,
            actual_question_uuid=self.request.question_id,
            citations=self.final_citations,
            data_visualizations=[primary_vis] if primary_vis else None,
            **rich_kwargs,
        )
        await self.channel.send_answer(AragAnswer(possible_answer=answer_obj))

        self.result.final_answer = self.final_text
        self.result.final_answer_citations = self.final_citations
        self.result.data_visualizations = list(self.final_visualizations)
        self.result.last_audit_episode_id = self.harness.last_audit_episode_id
        return self.result

    async def _record_tool_completed(self, event: HarnessEvent) -> None:
        call_id = str(event.payload.get("call_id", ""))
        tool_name = str(event.payload.get("tool", "tool"))
        started_entry = self._tool_starts.pop(call_id, None)
        elapsed = (
            time.monotonic() - started_entry[1]
            if started_entry is not None
            else float(event.payload.get("duration_ms", 0.0)) / 1000.0
        )
        raw_result = event.payload.get("result")
        await self._extract_contexts(raw_result)
        emitted_custom = call_id in self._tool_emitted_step
        self._tool_emitted_step.discard(call_id)
        if event.payload.get("direct_code_run") is True or emitted_custom:
            return

        preview = _summarize_result(raw_result)
        await self._add_step(
            step_module="harness_tool",
            step_title=f"Tool: {tool_name}",
            step_agent_path=f"/harness/tool/{tool_name}",
            timeit=elapsed,
            input_nuclia_tokens=(
                float(event.payload["input_nuclia_tokens"])
                if event.payload.get("input_nuclia_tokens") is not None
                else None
            ),
            output_nuclia_tokens=(
                float(event.payload["output_nuclia_tokens"])
                if event.payload.get("output_nuclia_tokens") is not None
                else None
            ),
            step_value=preview,
            external_usage=_parse_external_usage(event.payload.get("external_usage")),
        )

    async def _record_tool_failed(self, event: HarnessEvent) -> None:
        call_id = str(event.payload.get("call_id", ""))
        tool_name = str(event.payload.get("tool", "tool"))
        started_entry = self._tool_starts.pop(call_id, None)
        elapsed = (
            time.monotonic() - started_entry[1]
            if started_entry is not None
            else float(event.payload.get("duration_ms", 0.0)) / 1000.0
        )
        error_payload = event.payload.get("result", {})
        error_msg = (
            str(error_payload.get("error", "Tool execution failed"))
            if isinstance(error_payload, dict)
            else str(error_payload)
        )
        await self._add_step(
            step_module="harness_tool",
            step_title=f"Tool failed: {tool_name}",
            step_agent_path=f"/harness/tool/{tool_name}",
            timeit=elapsed,
            input_nuclia_tokens=(
                float(event.payload["input_nuclia_tokens"])
                if event.payload.get("input_nuclia_tokens") is not None
                else None
            ),
            output_nuclia_tokens=(
                float(event.payload["output_nuclia_tokens"])
                if event.payload.get("output_nuclia_tokens") is not None
                else None
            ),
            step_value="",
            error=error_msg,
            external_usage=_parse_external_usage(event.payload.get("external_usage")),
        )

    async def _extract_contexts(self, raw_result: Any) -> None:
        candidates: list[dict[str, Any]] = []
        if isinstance(raw_result, dict):
            unwrapped = raw_result.get("value", raw_result)
            if isinstance(unwrapped, dict):
                if isinstance(unwrapped.get("contexts"), list):
                    candidates.extend(
                        item
                        for item in unwrapped["contexts"]
                        if _is_context_candidate(item, from_contexts_list=True)
                    )
                elif _is_context_candidate(unwrapped):
                    candidates.append(unwrapped)
            elif isinstance(unwrapped, list):
                candidates.extend(
                    item for item in unwrapped if _is_context_candidate(item)
                )

        existing_ids = {item.id for item in self.result.contexts}
        for candidate in candidates:
            try:
                ctx = Context.model_validate(candidate)
            except Exception:
                continue
            if ctx.id in existing_ids:
                continue
            existing_ids.add(ctx.id)
            await self._save_context(ctx)


_CONTEXT_PAYLOAD_KEYS = frozenset(
    {"chunks", "images", "image_urls", "structured", "json_objects", "summary"}
)
_CONTEXT_ALL_KEYS = _CONTEXT_PAYLOAD_KEYS | {"id", "citations", "citations_id"}


def _is_context_candidate(item: Any, *, from_contexts_list: bool = False) -> bool:
    if not isinstance(item, dict):
        return False
    if from_contexts_list:
        return bool(item.keys() & _CONTEXT_PAYLOAD_KEYS)
    return (
        "chunks" in item
        and isinstance(item["chunks"], list)
        and ("id" in item or set(item.keys()).issubset(_CONTEXT_ALL_KEYS))
    )


def _summarize_result(raw_result: Any, max_chars: int = 500) -> str:
    if raw_result is None:
        return ""
    try:
        rendered = json.dumps(raw_result, default=str, ensure_ascii=False)
    except Exception:
        rendered = str(raw_result)
    if len(rendered) > max_chars:
        return rendered[:max_chars] + "..."
    return rendered


__all__ = ["HarnessEventBridge"]
