from __future__ import annotations

import asyncio
import keyword
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast
from uuid import uuid4

from a2a.types import a2a_pb2
from hyperforge.configure import toolkit
from hyperforge.harness_sdk import (
    BaseToolkit,
    HarnessContextType,
    HarnessEventType,
    HarnessSkill,
    HarnessTool,
    ToolCallContext,
    ToolkitConfig,
    ToolkitRuntime,
)
from hyperforge.interaction import Feedback
from hyperforge.models import Chunk, Context
from hyperforge.toolkits.common import (
    RetrievalOutput,
    resolve_manager,
    retrieval_context_factory,
)
from pydantic import BaseModel, Field

from .client import (
    RemoteFeedbackRequest,
    ResponseTextAccumulator,
    build_feedback_request,
    build_send_request,
    extract_feedback_request,
    extract_steps_from_stream_response,
    raise_for_terminal_task_error,
)
from .driver import A2ADriver


def build_feedback_data(remote: RemoteFeedbackRequest) -> dict[str, str]:
    """Build local correlation data linking a relayed feedback request to its remote A2A task."""
    return {
        "a2a_task_id": remote.task_id,
        "a2a_context_id": remote.context_id,
        "a2a_feedback_id": remote.feedback_id,
        "a2a_request_id": remote.request_id,
    }


def build_local_feedback(
    remote: RemoteFeedbackRequest,
    *,
    local_request_id: str,
    module: str = "a2a",
    agent_id: str = "a2a",
    timeout_ms: int = 60_000,
) -> Feedback:
    """Create a local `Feedback` model for a relayed remote A2A `input-required` request."""
    return Feedback(
        request_id=local_request_id,
        feedback_id=uuid4().hex,
        question=remote.question,
        module=module,
        agent_id=agent_id,
        data=build_feedback_data(remote),
        timeout_ms=timeout_ms,
        response_schema=remote.response_schema,
    )


def _safe_identifier(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return "skill"
    if cleaned[0].isdigit() or keyword.iskeyword(cleaned):
        return f"skill_{cleaned}"
    return cleaned


def _allocate_skill_tool_name(skill: a2a_pb2.AgentSkill, used_names: set[str]) -> str:
    raw_id = skill.id or skill.name or "skill"
    local_part = raw_id.split(":", 1)[1] if ":" in raw_id else raw_id
    candidate = _safe_identifier(local_part or raw_id)
    if candidate in used_names and ":" in raw_id:
        candidate = _safe_identifier(raw_id)
    if candidate in used_names:
        idx = 2
        while f"{candidate}_{idx}" in used_names:
            idx += 1
        candidate = f"{candidate}_{idx}"
    used_names.add(candidate)
    return candidate


def _format_skill_tool_description(
    card: a2a_pb2.AgentCard,
    skill: a2a_pb2.AgentSkill,
    fallback_agent_title: str,
) -> str:
    agent_name = card.name.strip() or fallback_agent_title
    skill_title = skill.name.strip() or skill.id.strip() or "Remote capability"
    skill_desc = skill.description.strip() or skill_title
    parts = [f"[{agent_name} — {skill_title}] {skill_desc}"]
    if card.description.strip() and card.description.strip() not in skill_desc:
        parts.append(f"Agent overview: {card.description.strip()}")
    if skill.tags:
        parts.append(f"Tags: {', '.join(skill.tags)}.")
    if skill.examples:
        examples_preview = "; ".join(
            ex.strip() for ex in skill.examples[:3] if ex.strip()
        )
        if examples_preview:
            parts.append(f"Examples: {examples_preview}.")
    return " ".join(parts)


class A2ASkillInput(BaseModel):
    question: str = Field(
        description=(
            "Self-contained question, prompt, or task payload to delegate to this "
            "remote A2A capability. Include all relevant entities and constraints."
        )
    )
    arguments: dict[str, str] = Field(
        default_factory=dict,
        description="Optional scalar key-value arguments forwarded in A2A routing metadata.",
    )


class A2AToolkitConfig(ToolkitConfig):
    toolkit: Literal["a2a"] = "a2a"
    source: str = Field(
        ...,
        title="A2A driver identifier",
        description="Identifier of the configured A2A driver.",
    )
    remote_workflow_id: str = Field(
        default="default",
        title="Remote workflow id",
        description="'workflow_id' routing metadata override sent to the remote A2A agent.",
    )
    extra_metadata: dict[str, str] = Field(
        default_factory=dict,
        title="Extra metadata",
        description="Additional metadata forwarded to the remote A2A message.",
    )
    valid_headers: list[str] = Field(
        default_factory=list,
        title="Valid headers to forward to the remote A2A agent",
        description=(
            "Request headers allowed for delegation. 'authorization' is sent as "
            "A2A transport authentication and is never included in message metadata."
        ),
    )


@toolkit(
    id="a2a",
    title="Agent2Agent (A2A) Client Toolkit",
    description=(
        "Discover remote A2A AgentCard skills as native Harness tools and skills "
        "with interactive feedback forwarding."
    ),
    config_schema=A2AToolkitConfig,
)
class A2AToolkit(BaseToolkit[A2AToolkitConfig]):
    toolkit_id = "a2a"

    def __init__(
        self, config: A2AToolkitConfig, *, namespace: str | None = None
    ) -> None:
        super().__init__(config, namespace=namespace)
        self.agent_card: a2a_pb2.AgentCard | None = None
        self._preloaded: bool = False

    @staticmethod
    def _extract_headers_from_context(exec_ctx: Mapping[str, Any]) -> dict[str, str]:
        raw: dict[str, str] = {}
        mem = exec_ctx.get("memory")
        if mem is not None and hasattr(mem, "headers"):
            raw.update(mem.headers)
        ctx_headers = exec_ctx.get("headers")
        if isinstance(ctx_headers, Mapping):
            raw.update({str(k): str(v) for k, v in ctx_headers.items()})
        return raw

    def _extract_headers(self, call_context: ToolCallContext) -> dict[str, str]:
        return self._extract_headers_from_context(
            call_context.harness.execution_context
        )

    def _authorization(self, headers: Mapping[str, str]) -> str | None:
        if "authorization" in self.config.valid_headers:
            return headers.get("authorization")
        return None

    def _resolve_workflow_id(self, skill_id: str) -> str:
        if self.config.remote_workflow_id != "default":
            return self.config.remote_workflow_id
        if ":" in skill_id:
            candidate = skill_id.split(":", 1)[1].strip()
            if candidate:
                return candidate
        return self.config.remote_workflow_id

    def _build_metadata(
        self,
        headers: Mapping[str, str],
        *,
        skill_id: str | None = None,
        arguments: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        forwarded_headers = {
            h: headers[h]
            for h in self.config.valid_headers
            if h != "authorization" and h in headers
        }
        metadata: dict[str, Any] = {
            "workflow_id": self._resolve_workflow_id(skill_id or ""),
        }
        if skill_id:
            metadata["skill_id"] = skill_id
        if forwarded_headers:
            metadata["headers"] = forwarded_headers
        if arguments:
            metadata["arguments"] = dict(arguments)
        metadata.update(self.config.extra_metadata)
        return metadata

    @staticmethod
    def _resolve_driver_from_runtime(
        runtime: ToolkitRuntime, source: str
    ) -> A2ADriver | None:
        drivers: Mapping[str, Any] = runtime.drivers
        if not drivers:
            ctx_drivers = runtime.execution_context.get("drivers")
            if isinstance(ctx_drivers, Mapping):
                drivers = ctx_drivers
            else:
                mgr = runtime.execution_context.get("manager")
                if mgr is not None and hasattr(mgr, "drivers"):
                    drivers = mgr.drivers
        drv = drivers.get(source)
        if drv is None:
            if drivers:
                raise ValueError(f"A2A driver {source!r} is not configured")
            return None
        return cast(A2ADriver, drv)

    async def preload(self, runtime: ToolkitRuntime) -> None:
        if self._preloaded:
            return
        driver = self._resolve_driver_from_runtime(runtime, self.config.source)
        if driver is None:
            return
        headers = self._extract_headers_from_context(runtime.execution_context)
        authorization = self._authorization(headers)
        try:
            async with asyncio.timeout(driver.config.read_timeout_seconds):
                card = await driver.agent_card(authorization=authorization)
        except TimeoutError as exc:
            raise ValueError(
                f"A2A AgentCard discovery timed out after {driver.config.read_timeout_seconds} seconds"
            ) from exc
        if not card.skills:
            raise ValueError(
                f"Remote A2A agent {self.config.source!r} advertised no skills in its AgentCard"
            )
        self.agent_card = card
        self._preloaded = True

    def _build_skill_tool(
        self,
        card: a2a_pb2.AgentCard,
        skill: a2a_pb2.AgentSkill,
        tool_name: str,
    ) -> HarnessTool[A2ASkillInput, RetrievalOutput]:
        cfg = self.config
        skill_id = skill.id or tool_name
        agent_label = card.name.strip() or cfg.title or "A2A remote agent"
        skill_label = skill.name.strip() or skill_id
        description = _format_skill_tool_description(card, skill, agent_label)

        async def execute(
            call_context: ToolCallContext, value: A2ASkillInput
        ) -> RetrievalOutput:
            manager = resolve_manager(call_context)
            drv = manager.drivers.get(cfg.source)
            if drv is None:
                raise ValueError(f"A2A driver {cfg.source!r} is not configured")
            driver = cast(A2ADriver, drv)

            all_headers = self._extract_headers(call_context)
            authorization = self._authorization(all_headers)
            metadata = self._build_metadata(
                all_headers,
                skill_id=skill_id,
                arguments=value.arguments,
            )

            accumulator = ResponseTextAccumulator()
            client = await driver.client(authorization=authorization)
            try:
                async with asyncio.timeout(driver.config.read_timeout_seconds):
                    request: a2a_pb2.SendMessageRequest | None = build_send_request(
                        value.question, metadata
                    )
                    while request is not None:
                        continuation: a2a_pb2.SendMessageRequest | None = None
                        async for response in client.send_message(request):
                            raise_for_terminal_task_error(response)
                            remote_fb = extract_feedback_request(response)
                            if remote_fb is not None:
                                user_reply = (
                                    await call_context.harness.request_feedback(
                                        question=remote_fb.question,
                                        response_schema=remote_fb.response_schema,
                                        timeout_ms=driver.config.read_timeout_seconds
                                        * 1000,
                                        module="a2a",
                                        data=build_feedback_data(remote_fb),
                                    )
                                )
                                if user_reply is None or not user_reply.strip():
                                    raise ValueError(
                                        "A2A remote feedback request was not answered"
                                    )
                                continuation = build_feedback_request(
                                    user_reply, remote_fb
                                )
                                break
                            for step in extract_steps_from_stream_response(response):
                                await call_context.harness.emit(
                                    HarnessEventType.WORKFLOW_STEP,
                                    {
                                        "module": step.module or "a2a",
                                        "title": step.title or "A2A step",
                                        "agent_path": step.agent_path
                                        or f"/harness/tool/a2a/{tool_name}",
                                        "value": step.value,
                                        "reason": step.reason,
                                    },
                                )
                            accumulator.add(response)
                        request = continuation
            except TimeoutError as exc:
                raise ValueError(
                    f"A2A request timed out after {driver.config.read_timeout_seconds} seconds"
                ) from exc
            finally:
                await client.close()

            answer = "\n".join(accumulator.texts())
            ctx = Context(
                agent_id=cfg.id,
                original_question_uuid=None,
                actual_question_uuid=None,
                question=value.question,
                title=f"{agent_label}: {skill_label}",
                source="a2a",
                agent="a2a",
                summary=answer,
                chunks=(
                    [
                        Chunk(
                            chunk_id=uuid4().hex,
                            text=answer,
                            origin_agent="a2a",
                        )
                    ]
                    if answer
                    else []
                ),
            )
            return RetrievalOutput(contexts=[ctx.model_dump(mode="json")])

        execute.__name__ = tool_name
        return HarnessTool(
            name=tool_name,
            description=description,
            handler=execute,
            context_type=HarnessContextType.RETRIEVAL,
            parameters_schema=A2ASkillInput.model_json_schema(),
            context_factory=retrieval_context_factory,
        )

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        if self.agent_card is None:
            return []
        used_names: set[str] = set()
        tools: list[HarnessTool[Any, Any]] = []
        for skill in self.agent_card.skills:
            tool_name = _allocate_skill_tool_name(skill, used_names)
            tools.append(self._build_skill_tool(self.agent_card, skill, tool_name))
        return tools

    async def build_skills(self) -> Sequence[HarnessSkill]:
        if self.agent_card is None:
            return [
                HarnessSkill(
                    id="a2a_connector_guide",
                    name=f"A2A Remote Connector ({self.config.source})",
                    description=(
                        f"Guidance for delegating capability calls to the {self.config.source} A2A agent."
                    ),
                    instructions=(
                        "Remote A2A agent `{namespace}` exposes its AgentCard skills as dedicated tools. "
                        "Remote agents do not share your local conversation state unless included in "
                        "`question`, so pass complete, self-contained questions with relevant entities "
                        "and constraints."
                    ),
                )
            ]

        card = self.agent_card
        agent_name = card.name.strip() or self.config.title or self.config.source
        used_names: set[str] = set()
        allocated: list[tuple[a2a_pb2.AgentSkill, str]] = [
            (skill, _allocate_skill_tool_name(skill, used_names))
            for skill in card.skills
        ]
        tool_names = tuple(tool_name for _, tool_name in allocated)

        overview_lines = [
            f"Connected A2A agent **{agent_name}** (`{self.config.source}`).",
        ]
        if card.description.strip():
            overview_lines.append(card.description.strip())
        if card.provider.organization.strip():
            provider_line = f"Provider: {card.provider.organization.strip()}"
            if card.provider.url.strip():
                provider_line += f" ({card.provider.url.strip()})"
            overview_lines.append(provider_line)
        if card.documentation_url.strip():
            overview_lines.append(f"Documentation: {card.documentation_url.strip()}")
        overview_lines.append(
            "Remote A2A capabilities do not share your local tool state unless included "
            "in `question`. Select the specific capability tool matching your goal and "
            "pass a complete, self-contained question."
        )

        skills: list[HarnessSkill] = [
            HarnessSkill(
                id="a2a_connector_guide",
                name=f"A2A Agent: {agent_name}",
                description=(
                    card.description.strip()
                    or f"Overview and capabilities of remote A2A agent {agent_name}."
                ),
                instructions="\n\n".join(overview_lines),
                recommended_tools=tool_names[:10],
            )
        ]

        for remote_skill, tool_name in allocated:
            skill_title = (
                remote_skill.name.strip() or remote_skill.id.strip() or tool_name
            )
            skill_desc = remote_skill.description.strip() or skill_title
            detail_lines = [
                f"Remote A2A capability **{skill_title}** (skill id `{remote_skill.id or tool_name}`) "
                f"served by **{agent_name}**.",
                skill_desc,
                f"Invoke via `{{namespace_prefix}}{tool_name}(question=...)` with a self-contained request.",
            ]
            if remote_skill.tags:
                detail_lines.append(f"Tags: {', '.join(remote_skill.tags)}")
            if remote_skill.examples:
                examples_bullets = "\n".join(
                    f"- {ex.strip()}" for ex in remote_skill.examples if ex.strip()
                )
                if examples_bullets:
                    detail_lines.append(f"Example prompts:\n{examples_bullets}")

            sample_question = (
                next((ex.strip() for ex in remote_skill.examples if ex.strip()), "")
                or f"Execute {skill_title}"
            )
            skills.append(
                HarnessSkill(
                    id=f"skill_{tool_name}",
                    name=f"{agent_name}: {skill_title}",
                    description=skill_desc,
                    instructions="\n\n".join(detail_lines),
                    recommended_tools=(tool_name,),
                    code_examples=(
                        f"res = {{namespace_prefix}}{tool_name}(question={sample_question!r})",
                    ),
                )
            )

        return skills


__all__ = [
    "A2ASkillInput",
    "A2AToolkit",
    "A2AToolkitConfig",
    "build_feedback_data",
    "build_local_feedback",
]
