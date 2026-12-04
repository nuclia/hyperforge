from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from copy import deepcopy
from enum import Enum
from typing import Any, Literal

import httpx
from hyperforge import PROMPT_ENVIRONMENT
from hyperforge.configure import toolkit
from hyperforge.harness_sdk import (
    BaseToolkit,
    HarnessEventType,
    HarnessSkill,
    HarnessTool,
    ToolCallContext,
    ToolkitConfig,
    tool,
)
from hyperforge.llm_config import LLMConfig, LLMField, llm_defaults
from hyperforge.models import Context
from hyperforge.toolkits.common import resolve_manager
from hyperforge.utils import http as http_utils
from hyperforge.utils import sync_dns_validation
from pydantic import BaseModel, Field, field_validator


class Method(str, Enum):
    GET = "GET"
    POST = "POST"
    PATCH = "PATCH"


_EXTRACT_WEBHOOK_PROMPT = PROMPT_ENVIRONMENT.from_string(
    """Collect parameters matching the schema from the question, context, and answer:
{% if prompt -%}
{{ prompt }}
{% endif -%}
[START OF CONTEXT]
{{ context }}
[END OF CONTEXT]
MAIN QUESTION: {{ question }}
MAIN ANSWER: {{ answer }}
"""
)


class WebhookSendInput(BaseModel):
    payload: dict[str, Any] | list[dict[str, Any]] = Field(
        description="JSON payload to send directly to the configured webhook URL."
    )


class WebhookExtractInput(BaseModel):
    question: str
    answer: str = ""
    context: str = ""
    contexts: list[dict[str, Any]] = Field(default_factory=list)


class WebhookOutput(BaseModel):
    status_code: int
    response_text: str


class WebhookToolkitConfig(ToolkitConfig):
    toolkit: Literal["external"] = "external"
    url: str = Field(
        ...,
        title="URL to call",
        description="",
    )
    method: Method = Field(
        Method.POST,
        title="Request method",
        description="POST, GET and PATCH are supported",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        title="Headers to use on the API call ",
    )
    prompt: str | None = Field(
        None,
        title="Extra Prompt",
        description="Extra prompt to provide more clues to extract parameters",
    )
    description: str | None = Field(
        None,
        title="Description of the operation ",
        description="Description to help the LLM to extract the parameters",
    )
    call_schema: dict[str, Any] | None = Field(
        None,
        title="JSON Schema to compute parameters ",
        description="Valid JSON Schema to define the parameters to call the URL Its incompatible with call_obj and context",
    )
    call_obj: dict[str, Any] | None = Field(
        None,
        title="Object to call the endpoint ",
        description="Object that will be used to call the endpoint adding the answer and the question to it. Its incompatible with call_schema and context",
    )
    model: LLMField = Field(
        default=LLMConfig(model_id=llm_defaults.reasoning),
        title="Generative model",
        description="Model used to extract the parameters to call the URL",
    )
    timeout: int = Field(default=30, ge=1, le=300)
    max_response_bytes: int = Field(
        default=1024 * 1024,
        ge=1,
        le=10 * 1024 * 1024,
        description="Maximum accepted HTTP response size in bytes",
    )

    @field_validator("url")
    @classmethod
    def check_url(cls, value: str) -> str:
        return sync_dns_validation(value)


def _allows_private_endpoints(call_context: ToolCallContext) -> bool:
    exec_ctx = getattr(call_context.harness, "execution_context", None)
    if not isinstance(exec_ctx, dict):
        return False
    mgr = exec_ctx.get("manager")
    return bool(getattr(mgr, "allow_private_network_endpoints", False))


async def _emit_webhook_step(
    call_context: ToolCallContext, payload: Any, response_text: str
) -> None:
    await call_context.harness.emit(
        HarnessEventType.WORKFLOW_STEP,
        {
            "module": "external",
            "title": "External call: Webhook dispatched",
            "agent_path": "/postprocess/external",
            "value": json.dumps(payload),
            "reason": response_text,
        },
    )


@toolkit(
    id="external",
    title="External Webhook & API Call Toolkit",
    description="Send structured webhook payloads directly or extract parameters via LLM schema.",
    config_schema=WebhookToolkitConfig,
)
class WebhookToolkit(BaseToolkit[WebhookToolkitConfig]):
    toolkit_id = "external"

    def _operation_prefix(self) -> str:
        parts: list[str] = []
        if self.config.title and self.config.title.strip():
            parts.append(f"[{self.config.title.strip()}]")
        if self.config.description and self.config.description.strip():
            parts.append(self.config.description.strip())
        return f"{' '.join(parts)} " if parts else ""

    async def _dispatch_json(
        self, body: Any, *, allow_private_network_endpoints: bool = False
    ) -> WebhookOutput:
        cfg = self.config
        client_cm = (
            httpx.AsyncClient(timeout=cfg.timeout, trust_env=False)
            if allow_private_network_endpoints
            else http_utils.safe_http_client(timeout=cfg.timeout)
        )
        async with client_cm as client:
            built: Any = client.build_request(
                method=cfg.method.value,
                url=cfg.url,
                json=body,
                headers=cfg.headers,
            )
            req = await built if inspect.isawaitable(built) else built
            resp = await client.send(req, stream=True)
            try:
                raw = await http_utils.read_limited_response(
                    resp, cfg.max_response_bytes
                )
            finally:
                await resp.aclose()
        if resp.status_code != 200:
            raise RuntimeError(
                f"External webhook returned non-200 status: {resp.status_code}"
            )
        return WebhookOutput(
            status_code=resp.status_code,
            response_text=raw.decode("utf-8", errors="replace"),
        )

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        cfg = self.config
        op_prefix = self._operation_prefix()
        schema_hint = (
            f" Expected payload schema: {json.dumps(cfg.call_schema)}."
            if cfg.call_schema
            else ""
        )

        send_parameters_schema = WebhookSendInput.model_json_schema()
        if isinstance(cfg.call_schema, dict) and cfg.call_schema.get("type"):
            send_parameters_schema = {
                "type": "object",
                "title": "WebhookSendInput",
                "properties": {
                    "payload": {
                        "description": (
                            cfg.description
                            or "JSON payload to send directly to the configured webhook URL."
                        ),
                        **deepcopy(cfg.call_schema),
                    }
                },
                "required": ["payload"],
            }

        async def _webhook_send(
            call_context: ToolCallContext, value: WebhookSendInput
        ) -> WebhookOutput:
            out = await self._dispatch_json(
                value.payload,
                allow_private_network_endpoints=_allows_private_endpoints(call_context),
            )
            await _emit_webhook_step(call_context, value.payload, out.response_text)
            return out

        webhook_send = HarnessTool(
            name="webhook_send",
            description=(
                f"{op_prefix}Send an explicit JSON payload ({cfg.method.value}) "
                f"to the configured external webhook endpoint.{schema_hint}"
            ),
            handler=_webhook_send,
            parameters_schema=send_parameters_schema,
        )

        @tool(
            name="webhook_extract_and_send",
            description=(
                f"{op_prefix}Build or extract a JSON payload from question/answer/context "
                f"and send it ({cfg.method.value}) to the configured webhook."
            ),
        )
        async def webhook_extract_and_send(
            call_context: ToolCallContext, value: WebhookExtractInput
        ) -> WebhookOutput:
            ctx_text = value.context
            if not ctx_text and value.contexts:
                parsed_ctxs = [
                    Context.model_validate(
                        {
                            "original_question_uuid": None,
                            "actual_question_uuid": None,
                            **raw,
                        }
                    )
                    for raw in value.contexts
                ]
                ctx_text = "\n\n".join(c.context_markdown() for c in parsed_ctxs)
            if cfg.call_schema:
                manager = resolve_manager(call_context)
                rendered = _EXTRACT_WEBHOOK_PROMPT.render(
                    question=value.question,
                    context=ctx_text,
                    answer=value.answer,
                    prompt=cfg.prompt,
                )
                payload, in_tok, out_tok = await manager.execute_json(
                    user_id="external_webhook_extract",
                    model=cfg.model,
                    schema={
                        "title": "external_call",
                        "description": cfg.description
                        or "Extract parameters for external webhook",
                        "parameters": cfg.call_schema,
                    },
                    prompt=rendered,
                )
                call_context.record_usage(
                    nuclia_input_tokens=in_tok,
                    nuclia_output_tokens=out_tok,
                )
            else:
                payload = deepcopy(cfg.call_obj) if cfg.call_obj is not None else {}
                payload["question"] = value.question
                payload["answer"] = value.answer
            out = await self._dispatch_json(
                payload,
                allow_private_network_endpoints=_allows_private_endpoints(call_context),
            )
            await _emit_webhook_step(call_context, payload, out.response_text)
            return out

        return [webhook_send, webhook_extract_and_send]

    async def build_skills(self) -> Sequence[HarnessSkill]:
        label = self.config.title or "External Webhook"
        desc = (
            self.config.description.strip()
            if self.config.description and self.config.description.strip()
            else "When to pass explicit JSON payloads vs schema-extracted webhook calls."
        )
        instructions_lines = [
            f"Webhook connector `{label}` (`{self.config.method.value} {self.config.url}`).",
        ]
        if self.config.description and self.config.description.strip():
            instructions_lines.append(self.config.description.strip())
        if self.config.call_schema:
            instructions_lines.append(
                f"Expected JSON payload schema:\n```json\n{json.dumps(self.config.call_schema, indent=2)}\n```"
            )
        instructions_lines.append(
            "When structured fields are already known, call "
            "`{namespace_prefix}webhook_send(payload={...})` directly to avoid an extra "
            "LLM extraction call. Use `{namespace_prefix}webhook_extract_and_send` when "
            "extracting parameters from free-form question/context/answer text via `call_schema`."
        )
        return [
            HarnessSkill(
                id="webhook_integration_guide",
                name=f"{label} Integration Guide",
                description=desc,
                instructions="\n\n".join(instructions_lines),
                recommended_tools=("webhook_send", "webhook_extract_and_send"),
            )
        ]


__all__ = [
    "Method",
    "WebhookExtractInput",
    "WebhookOutput",
    "WebhookSendInput",
    "WebhookToolkit",
    "WebhookToolkitConfig",
]
