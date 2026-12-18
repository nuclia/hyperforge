"""Focused turn request, channel, and result models replacing legacy QuestionMemory."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from hyperforge.interaction import (
    AnswerOperation,
    AragAnswer,
    Feedback,
    OAuthAuthenticateURL,
    StreamingChunk,
)
from hyperforge.models import (
    AnswerCitations,
    Context,
    HistoryQuestionAnswer,
    Rule,
    Step,
    Visualization,
)
from hyperforge.pubsub import UserToAgentInteraction


@dataclass
class InteractionChannel:
    """Transport callbacks bridging an active turn to WS, NDJSON, MCP, or A2A."""

    emit_answer: Callable[[AragAnswer], Awaitable[None]] | None = None
    request_feedback: (
        Callable[[Feedback], Awaitable[UserToAgentInteraction | None]] | None
    ) = None
    request_oauth: Callable[[OAuthAuthenticateURL], Awaitable[None]] | None = None
    recv_oauth_callback: Callable[[str, str], Awaitable[str | None]] | None = None

    async def send_answer(self, answer: AragAnswer) -> None:
        if self.emit_answer is not None:
            await self.emit_answer(answer)

    async def emit_streaming_chunk(
        self,
        chunk: StreamingChunk | None = None,
        *,
        reasoning: bool = False,
        agent_request: str | None = None,
    ) -> None:
        if self.emit_answer is None:
            return
        answer = AragAnswer(
            operation=(
                AnswerOperation.REASONING if reasoning else AnswerOperation.ANSWER_CHUNK
            )
        )
        if agent_request is not None:
            answer.agent_request = agent_request
        if chunk is not None:
            if reasoning:
                answer.reasoning = chunk
            else:
                answer.streaming_response_chunk = chunk
        await self.emit_answer(answer)

    async def send_feedback(self, feedback: Feedback) -> UserToAgentInteraction | None:
        if self.request_feedback is not None:
            return await self.request_feedback(feedback)
        return None

    async def send_oauth(self, oauth: OAuthAuthenticateURL) -> None:
        if self.request_oauth is not None:
            await self.request_oauth(oauth)

    async def wait_oauth_callback(
        self, question_id: str, oauth_uuid: str
    ) -> str | None:
        if self.recv_oauth_callback is not None:
            return await self.recv_oauth_callback(question_id, oauth_uuid)
        return None


@dataclass
class TurnRequest:
    """Per-turn input context passed into `HarnessAgent` and `HarnessEventBridge`."""

    question: str
    session_id: str = "default_session"
    agent_id: str = "default"
    account_id: str = "default"
    config_id: str = "default"
    question_id: str = field(default_factory=lambda: uuid4().hex)
    headers: dict[str, str] = field(default_factory=dict)
    arguments: dict[str, str] = field(default_factory=dict)
    rules: list[Rule | str] = field(default_factory=list)
    user_info: dict[str, str] = field(default_factory=dict)
    streaming: bool = False
    chat_history: list[HistoryQuestionAnswer] | None = None


@dataclass
class TurnResult:
    """Structured turn outcome produced by `HarnessEventBridge` / `HarnessAgent`."""

    question_id: str
    question: str
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    final_answer: str | None = None
    is_answered: bool = False
    final_answer_citations: AnswerCitations | None = None
    final_answer_urls: list[str] = field(default_factory=list)
    data_visualizations: list[Visualization] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    contexts: list[Context] = field(default_factory=list)
    future_questions: list[str] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    last_audit_episode_id: str | None = None


__all__ = ["InteractionChannel", "TurnRequest", "TurnResult"]
