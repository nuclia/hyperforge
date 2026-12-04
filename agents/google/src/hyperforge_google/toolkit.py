from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal, cast
from uuid import uuid4

from google.genai.types import (
    GenerateContentConfig,
    GoogleSearch,
    ThinkingConfig,
)
from google.genai.types import (
    Tool as GenAITool,
)
from hyperforge.configure import toolkit
from hyperforge.harness_sdk import (
    BaseToolkit,
    HarnessContextType,
    HarnessEventType,
    HarnessSkill,
    HarnessTool,
    ToolCallContext,
    ToolkitConfig,
    tool,
)
from hyperforge.models import (
    Chunk,
    Context,
    ExternalUsage,
    ExternalUsageOperation,
)
from hyperforge.toolkits.common import (
    RetrievalOutput,
    resolve_manager,
    retrieval_context_factory,
)
from hyperforge.utils.http import safe_http_client
from pydantic import BaseModel, Field

from .driver import GoogleDriver


class GoogleSearchInput(BaseModel):
    question: str = Field(description="Web search query or question.")


class GoogleSearchToolkitConfig(ToolkitConfig):
    toolkit: Literal["google"] = "google"
    source: str = "google"
    gen_model_id: str = "gemini-3.6-flash"


@toolkit(
    id="google",
    title="Google Grounded Web Search Toolkit",
    description="Grounded internet search via Google Gemini with resolved source URLs.",
    config_schema=GoogleSearchToolkitConfig,
)
class GoogleSearchToolkit(BaseToolkit[GoogleSearchToolkitConfig]):
    toolkit_id = "google"

    async def build_tools(self) -> Sequence[HarnessTool[Any, Any]]:
        cfg = self.config
        search_tool = GenAITool(google_search=GoogleSearch())

        @tool(
            name="internet_search",
            description="Perform a grounded web search using Google Gemini and return cited chunks.",
            context_type=HarnessContextType.RETRIEVAL,
            context_factory=retrieval_context_factory,
        )
        async def internet_search(
            call_context: ToolCallContext, value: GoogleSearchInput
        ) -> RetrievalOutput:
            manager = resolve_manager(call_context)
            drv = manager.drivers.get(cfg.source)
            if drv is None:
                raise ValueError(f"Google driver {cfg.source!r} is not configured")
            driver = cast(GoogleDriver, drv)

            t0 = time.monotonic()
            response = await driver.client.aio.models.generate_content(
                model=cfg.gen_model_id,
                contents=value.question,
                config=GenerateContentConfig(
                    tools=[search_tool],
                    response_modalities=["TEXT"],
                    thinking_config=ThinkingConfig(include_thoughts=True),
                ),
            )
            usage = response.usage_metadata if response is not None else None
            ext_usage = ExternalUsage(
                operation=ExternalUsageOperation.INTERNET_SEARCH,
                provider="google",
                model=(
                    (response.model_version if response is not None else None)
                    or cfg.gen_model_id
                ),
                input_tokens=int(usage.prompt_token_count or 0) if usage else 0,
                output_tokens=(
                    int(usage.candidates_token_count or 0)
                    + int(usage.thoughts_token_count or 0)
                    + int(usage.tool_use_prompt_token_count or 0)
                    if usage
                    else 0
                ),
                requests=1,
            )
            call_context.record_usage(external_usage=[ext_usage])

            ctx = Context(
                agent_id=cfg.id,
                original_question_uuid=None,
                actual_question_uuid=None,
                question=value.question,
                source="google",
                agent="google",
                title=cfg.title or "Internet search with Google",
            )
            answer = ""
            reasoning = ""
            resolved_urls: dict[int, str] = {}
            if (
                response
                and response.candidates
                and response.candidates[0].content
                and response.candidates[0].content.parts
            ):
                candidate = response.candidates[0]
                if candidate.content and candidate.content.parts:
                    for part in candidate.content.parts:
                        if part.thought is True and part.text is not None:
                            reasoning += part.text
                        elif part.text is not None:
                            answer += part.text
                if (
                    candidate.grounding_metadata
                    and candidate.grounding_metadata.grounding_chunks
                ):
                    async with safe_http_client() as http_client:
                        for idx, g_chunk in enumerate(
                            candidate.grounding_metadata.grounding_chunks
                        ):
                            if g_chunk.web is not None and g_chunk.web.uri is not None:
                                resp = await http_client.get(g_chunk.web.uri)
                                resolved_urls[idx] = resp.headers.get(
                                    "location", g_chunk.web.uri
                                )
                if (
                    candidate.grounding_metadata
                    and candidate.grounding_metadata.grounding_supports
                ):
                    for ground in candidate.grounding_metadata.grounding_supports:
                        urls = [
                            resolved_urls[i]
                            for i in (ground.grounding_chunk_indices or [])
                            if i in resolved_urls
                        ]
                        seg_text = (
                            ground.segment.text
                            if ground.segment and ground.segment.text
                            else ""
                        )
                        ctx.chunks.append(
                            Chunk(
                                chunk_id=uuid4().hex,
                                text=seg_text,
                                url=urls,
                                origin_url=urls[0] if urls else None,
                                origin_agent="google",
                            )
                        )
            ctx.summary = answer
            title_prefix = f"{cfg.title}: " if cfg.title else ""
            await call_context.harness.emit(
                HarnessEventType.WORKFLOW_STEP,
                {
                    "module": "google",
                    "title": f"{title_prefix}Search results",
                    "agent_path": f"/context/{cfg.id or 'default'}",
                    "reason": reasoning,
                    "value": f"{len(ctx.chunks)} results found",
                    "timeit": time.monotonic() - t0,
                    "external_usage": [ext_usage.model_dump(mode="json")],
                },
            )
            return RetrievalOutput(contexts=[ctx.model_dump(mode="json")])

        return [internet_search]

    async def build_skills(self) -> Sequence[HarnessSkill]:
        return [
            HarnessSkill(
                id="google_search_guide",
                name="Google Grounded Web Search Guide",
                description="When and how to query current public web information via Google Search.",
                instructions=(
                    "Use `{namespace_prefix}internet_search` for current events, public "
                    "market facts, or external documentation not present in internal Knowledge Boxes. "
                    "Formulate concise, unambiguous search queries and preserve returned origin URLs."
                ),
                recommended_tools=("internet_search",),
            )
        ]


__all__ = [
    "GoogleSearchInput",
    "GoogleSearchToolkit",
    "GoogleSearchToolkitConfig",
]
