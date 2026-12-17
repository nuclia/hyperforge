"""A2A ``AgentExecutor`` bridging incoming A2A messages to Hyperforge."""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator
from uuid import uuid4

from a2a.helpers import new_task
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from a2a.utils.errors import InvalidParamsError

from hyperforge.a2a import logger
from hyperforge.a2a.context import A2AServerContext
from hyperforge.a2a.task_store import PendingTaskRecord
from hyperforge.api.models import InteractionRequest
from hyperforge.api.v2.interaction import Shutdown, WebsocketReceiver, stream_response
from hyperforge.broker import AgentTimeoutError
from hyperforge.db import exceptions
from hyperforge.interaction import AnswerOperation, AragAnswer, ARAGException
from hyperforge.pubsub import AgentAnswer, AgentDone, UserToAgentInteraction

if TYPE_CHECKING:
    from hyperforge.servers.models import A2AServerRecord

_PLATFORM_IDENTITY_HEADERS = frozenset(
    {
        "x-stf-user",
        "x-stf-account",
        "x-stf-account-type",
        "x-nucliadb-user",
        "x-nucliadb-roles",
        "x-nucliadb-security-groups",
    }
)

# Metadata keys read from the incoming A2A message to route the interaction.
META_SKILL_ID = "skill_id"
META_SESSION = "session"
META_HEADERS = "headers"
META_ARGUMENTS = "arguments"
META_FEEDBACK_ID = "feedback_id"
_ALLOWED_METADATA = {
    META_SKILL_ID,
    META_SESSION,
    META_HEADERS,
    META_ARGUMENTS,
    META_FEEDBACK_ID,
}


@dataclass(frozen=True)
class A2ARouting:
    account: str
    agent_id: str
    session: str
    headers: dict[str, str]
    arguments: dict[str, str]


@dataclass
class PendingA2ATask:
    context_id: str
    feedback_id: str
    request_id: str
    receiver: WebsocketReceiver
    response_stream: AsyncIterator[AragAnswer]


def _owner_reply_subject(owner_instance_id: str, task_id: str) -> str:
    return f"hyperforge:a2a:feedback:{owner_instance_id}:{task_id}"


def _owner_cancel_subject(owner_instance_id: str, task_id: str) -> str:
    return f"hyperforge:a2a:cancel:{owner_instance_id}:{task_id}"


def _text_part(text: str) -> a2a_pb2.Part:
    return a2a_pb2.Part(text=text)


def _optional_string(metadata: dict[str, Any], name: str) -> str | None:
    value = metadata.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"A2A metadata '{name}' must be a non-empty string")
    return value


def _string_mapping(metadata: dict[str, Any], name: str) -> dict[str, str]:
    value = metadata.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"A2A metadata '{name}' must be an object")

    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"A2A metadata '{name}' must use non-empty string keys")
        if isinstance(item, (dict, list)) or item is None:
            raise ValueError(f"A2A metadata '{name}.{key}' must be a scalar value")
        result[key] = str(item)
    return result


def parse_routing_metadata(
    metadata: dict[str, Any], settings: Any, context_id: str
) -> A2ARouting:
    """Validate client metadata against the fixed A2A server identity."""
    unknown_keys = set(metadata).difference(_ALLOWED_METADATA)
    if unknown_keys:
        keys = ", ".join(sorted(unknown_keys))
        raise ValueError(f"Unknown A2A metadata field(s): {keys}")

    if not settings.a2a_account or not settings.a2a_agent_id:
        raise ValueError("A2A server identity is not configured")

    raw_headers = _string_mapping(metadata, META_HEADERS)
    headers: dict[str, str] = {}
    for header, value in raw_headers.items():
        normalized_header = header.lower()
        if normalized_header in headers:
            raise ValueError(
                f"A2A metadata contains duplicate header: {normalized_header}"
            )
        headers[normalized_header] = value
    allowed_headers = {
        header.lower() for header in settings.a2a_allowed_forwarded_headers
    }
    disallowed_headers = [header for header in headers if header not in allowed_headers]
    if disallowed_headers:
        headers_list = ", ".join(sorted(disallowed_headers))
        raise ValueError(f"A2A metadata contains disallowed header(s): {headers_list}")

    return A2ARouting(
        account=settings.a2a_account,
        agent_id=settings.a2a_agent_id,
        session=_optional_string(metadata, META_SESSION) or context_id,
        headers=headers,
        arguments=_string_mapping(metadata, META_ARGUMENTS),
    )


def resolve_server_routing_metadata(
    metadata: dict[str, Any],
    server_config: "A2AServerRecord",
    context_id: str,
    request_headers: Mapping[str, str] | None = None,
) -> A2ARouting:
    """Resolve A2A skill routing and metadata against a multi-skill A2AServerRecord."""
    unknown_keys = set(metadata).difference(_ALLOWED_METADATA)
    if unknown_keys:
        keys = ", ".join(sorted(unknown_keys))
        raise ValueError(f"Unknown A2A metadata field(s): {keys}")

    enabled_skills = {s.id: s for s in server_config.skills if s.enabled}
    if not enabled_skills:
        raise ValueError(
            f"A2A server {server_config.server_id!r} has no enabled skills"
        )

    skill_id = _optional_string(metadata, META_SKILL_ID)
    if skill_id is not None:
        selected_skill = enabled_skills.get(skill_id)
        if selected_skill is None:
            raise ValueError(f"Unknown or disabled A2A skill_id: {skill_id}")
    elif (
        server_config.default_skill_id
        and server_config.default_skill_id in enabled_skills
    ):
        selected_skill = enabled_skills[server_config.default_skill_id]
    elif len(enabled_skills) == 1:
        selected_skill = next(iter(enabled_skills.values()))
    else:
        available = ", ".join(sorted(enabled_skills))
        raise ValueError(
            f"A2A metadata 'skill_id' is required; available skills: {available}"
        )

    raw_headers = _string_mapping(metadata, META_HEADERS)
    headers: dict[str, str] = {}
    for header, value in raw_headers.items():
        normalized_header = header.lower()
        if normalized_header in headers:
            raise ValueError(
                f"A2A metadata contains duplicate header: {normalized_header}"
            )
        headers[normalized_header] = value

    allowed_headers = {h.lower() for h in server_config.allowed_forwarded_headers}
    disallowed_headers = [h for h in headers if h not in allowed_headers]
    if disallowed_headers:
        headers_list = ", ".join(sorted(disallowed_headers))
        raise ValueError(f"A2A metadata contains disallowed header(s): {headers_list}")

    if request_headers:
        for hdr_key, hdr_val in request_headers.items():
            lower_key = hdr_key.lower()
            if (
                lower_key in _PLATFORM_IDENTITY_HEADERS or lower_key in allowed_headers
            ) and lower_key not in headers:
                headers[lower_key] = hdr_val

    arguments = {
        **selected_skill.default_arguments,
        **_string_mapping(metadata, META_ARGUMENTS),
    }

    return A2ARouting(
        account=server_config.account,
        agent_id=selected_skill.agent_id,
        session=_optional_string(metadata, META_SESSION) or context_id,
        headers=headers,
        arguments=arguments,
    )


def arag_answer_to_parts(msg: AragAnswer) -> list[a2a_pb2.Part]:
    """Extract the human-facing text parts from an ``AragAnswer`` chunk."""
    parts: list[a2a_pb2.Part] = []
    if msg.answer:
        parts.append(_text_part(msg.answer))
    elif msg.streaming_response_chunk and msg.streaming_response_chunk.text:
        parts.append(_text_part(msg.streaming_response_chunk.text))
    elif msg.generated_text:
        parts.append(_text_part(msg.generated_text))
    return parts


async def publish_step(updater: TaskUpdater, msg: AragAnswer) -> bool:
    if msg.step is None:
        return False
    step = msg.step
    await updater.add_artifact(
        [_text_part(step.title)],
        name="step",
        metadata={
            "module": step.module,
            "title": step.title,
            "reason": step.reason or "",
            "value": step.value or "",
            "agent_path": step.agent_path,
        },
    )
    return True


class HyperforgeA2AExecutor(AgentExecutor):
    """Runs a Hyperforge interaction in response to an A2A ``message/send``."""

    def __init__(self, context: A2AServerContext):
        self.app = context
        self._pending_tasks: dict[str, PendingA2ATask] = {}
        self._pending_waiters: dict[str, asyncio.Task[None]] = {}
        self._cancel_waiters: dict[str, asyncio.Task[None]] = {}
        self._cancelled_tasks: set[str] = set()
        self._active_receivers: dict[str, WebsocketReceiver] = {}
        self._instance_id = uuid4().hex
        self._task_store = context.task_store

    def _ttl_seconds(self) -> int:
        return int(getattr(self.app.settings, "a2a_task_ttl_seconds", 300))

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or uuid4().hex
        context_id = context.context_id or uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)

        if context.current_task is not None:
            await self._forward_feedback(context, updater)
            return

        # A2A requires a Task to be enqueued before any status/artifact events.
        await event_queue.enqueue_event(
            new_task(
                task_id,
                context_id,
                a2a_pb2.TaskState.TASK_STATE_SUBMITTED,
            )
        )

        try:
            server_config = getattr(self.app, "server_config", None)
            if server_config is not None:
                req_headers: Mapping[str, str] | None = None
                if context.call_context is not None:
                    raw_hdrs = context.call_context.state.get("headers")
                    if isinstance(raw_hdrs, Mapping):
                        req_headers = raw_hdrs
                routing = resolve_server_routing_metadata(
                    dict(context.metadata or {}),
                    server_config,
                    context_id,
                    req_headers,
                )
            else:
                routing = parse_routing_metadata(
                    dict(context.metadata or {}), self.app.settings, context_id
                )
        except ValueError as exc:
            await updater.failed(updater.new_agent_message([_text_part(str(exc))]))
            return

        question = context.get_user_input()
        if not question:
            await updater.failed(
                updater.new_agent_message(
                    [_text_part("Empty message: no text content to process.")]
                )
            )
            return

        try:
            await self.app.agent_manager.ensure_agent_exists(
                routing.account, routing.agent_id
            )
        except exceptions.NotFoundError:
            await updater.failed(
                updater.new_agent_message(
                    [_text_part(f"Unknown agent: {routing.agent_id}")]
                )
            )
            return

        await updater.start_work()

        interaction = InteractionRequest(
            question=question,
            headers=routing.headers,
            arguments=routing.arguments,
        )
        receiver = WebsocketReceiver(websocket=None)
        response_stream = stream_response(
            self.app,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            receiver,
            routing.account,
            routing.agent_id,
            routing.session,
            interaction,
        )

        await self._task_store.save_owner(task_id, self._instance_id)
        self._active_receivers[task_id] = receiver
        self._start_cancel_waiter(task_id)
        try:
            await self._stream_until_pause(task_id, updater, receiver, response_stream)
        except Exception:  # pragma: no cover - defensive
            logger.exception("A2A interaction failed")
            was_cancelled = task_id in self._cancelled_tasks
            self._cancel_feedback_waiter(task_id)
            await self._discard_pending_task(task_id)
            await self._finish_owned_task(task_id)
            if not was_cancelled:
                await updater.failed(
                    updater.new_agent_message([_text_part("Internal A2A error")])
                )
        finally:
            self._active_receivers.pop(task_id, None)

    async def _forward_feedback(
        self, context: RequestContext, updater: TaskUpdater
    ) -> None:
        task_id = context.task_id
        if task_id is None:  # pragma: no cover - RequestContext always has one here
            await updater.failed(
                updater.new_agent_message([_text_part("Missing task_id")])
            )
            return

        metadata = dict(context.metadata or {})
        feedback_id = metadata.get(META_FEEDBACK_ID)
        if not isinstance(feedback_id, str):
            raise InvalidParamsError("Invalid or missing feedback_id")

        response = context.get_user_input()
        if not response:
            raise InvalidParamsError("Empty feedback response")

        pending_record = await self._task_store.get_pending(task_id)
        if pending_record is None:
            await updater.failed(
                updater.new_agent_message([_text_part("A2A task has expired")])
            )
            return
        if (
            pending_record.context_id != (context.context_id or "")
            or pending_record.feedback_id != feedback_id
        ):
            raise InvalidParamsError("Feedback does not match the pending A2A task")

        await updater.start_work()
        record = await self._task_store.claim_pending(
            task_id, context.context_id or "", feedback_id
        )
        if record is None:
            await updater.failed(
                updater.new_agent_message([_text_part("A2A task has expired")])
            )
            return

        relay_topic = f"hyperforge:a2a:relay:{uuid4().hex}"
        try:
            await self.app.broker.send_reply(
                _owner_reply_subject(record.owner_instance_id, task_id),
                json.dumps(
                    {
                        "request_id": record.request_id,
                        "response": response,
                        "relay_topic": relay_topic,
                    }
                ),
            )
        except Exception:  # pragma: no cover - broker failure handling
            logger.exception("A2A feedback delivery failed")
            await self._task_store.remove(task_id)
            await updater.failed(
                updater.new_agent_message(
                    [
                        _text_part(
                            "A2A feedback could not be delivered; resend the request"
                        )
                    ]
                )
            )
            return

        try:
            async for message in self._subscribe_relay(relay_topic):
                if isinstance(message, AgentAnswer):
                    answer = message.answer
                    if answer.operation == AnswerOperation.ERROR:
                        detail = (
                            answer.exception.detail
                            if answer.exception
                            else "Unknown error"
                        )
                        await updater.failed(
                            updater.new_agent_message([_text_part(detail)])
                        )
                        return
                    if (
                        answer.operation == AnswerOperation.AGENT_REQUEST
                        and answer.feedback
                    ):
                        await updater.requires_input(
                            updater.new_agent_message(
                                [_text_part(answer.feedback.question)],
                                metadata={
                                    "feedback_id": answer.feedback.feedback_id,
                                    "response_schema": answer.feedback.response_schema,
                                    "request_id": answer.feedback.request_id,
                                    "agent_id": answer.feedback.agent_id,
                                    "module": answer.feedback.module,
                                },
                            )
                        )
                        return
                    if await publish_step(updater, answer):
                        continue
                    parts = arag_answer_to_parts(answer)
                    if parts:
                        await updater.add_artifact(parts, name="answer")
                elif isinstance(message, AgentDone):
                    await updater.complete()
                    return
        except Exception:  # pragma: no cover - broker failure handling
            logger.exception("A2A feedback relay failed")
            await updater.failed(
                updater.new_agent_message(
                    [
                        _text_part(
                            "A2A task was interrupted by a server restart; "
                            "resend the request to continue"
                        )
                    ]
                )
            )

    async def _subscribe_relay(self, relay_topic: str) -> AsyncIterator[Any]:
        cursor = "0"
        async with asyncio.timeout(self._ttl_seconds()):
            while True:
                try:
                    async for next_cursor, message in self.app.broker.subscribe(
                        relay_topic, cursor
                    ):
                        cursor = next_cursor
                        yield message
                    return
                except AgentTimeoutError:
                    continue

    async def _stream_until_pause(
        self,
        task_id: str,
        updater: TaskUpdater,
        receiver: WebsocketReceiver,
        response_stream: AsyncIterator[AragAnswer],
    ) -> None:
        async for msg in response_stream:
            if task_id in self._cancelled_tasks:
                await self._finish_owned_task(task_id)
                return
            if msg.operation == AnswerOperation.ERROR:
                detail = msg.exception.detail if msg.exception else "Unknown error"
                await self._finish_owned_task(task_id)
                await updater.failed(updater.new_agent_message([_text_part(detail)]))
                return
            if msg.operation == AnswerOperation.AGENT_REQUEST and msg.feedback:
                self._pending_tasks[task_id] = PendingA2ATask(
                    context_id=updater.context_id,
                    feedback_id=msg.feedback.feedback_id,
                    request_id=msg.feedback.request_id,
                    receiver=receiver,
                    response_stream=response_stream,
                )
                await self._task_store.save_pending(
                    PendingTaskRecord(
                        task_id=task_id,
                        context_id=updater.context_id,
                        feedback_id=msg.feedback.feedback_id,
                        request_id=msg.feedback.request_id,
                        owner_instance_id=self._instance_id,
                    )
                )
                self._start_feedback_waiter(task_id)
                await asyncio.sleep(0)
                await updater.requires_input(
                    updater.new_agent_message(
                        [_text_part(msg.feedback.question)],
                        metadata={
                            "feedback_id": msg.feedback.feedback_id,
                            "response_schema": msg.feedback.response_schema,
                            "request_id": msg.feedback.request_id,
                            "agent_id": msg.feedback.agent_id,
                            "module": msg.feedback.module,
                        },
                    )
                )
                return
            if msg.operation == AnswerOperation.DONE:
                self._pending_tasks.pop(task_id, None)
                await self._task_store.remove(task_id)
                await self._finish_owned_task(task_id)
                await updater.complete()
                return

            if await publish_step(updater, msg):
                continue
            parts = arag_answer_to_parts(msg)
            if parts:
                await updater.add_artifact(parts, name="answer")

        if task_id in self._cancelled_tasks:
            await self._finish_owned_task(task_id)
            return
        await self._discard_pending_task(task_id)
        await self._finish_owned_task(task_id)
        await updater.failed(
            updater.new_agent_message(
                [_text_part("Hyperforge response stream ended unexpectedly")]
            )
        )

    def _start_feedback_waiter(self, task_id: str) -> None:
        self._cancel_feedback_waiter(task_id)
        self._pending_waiters[task_id] = asyncio.create_task(
            self._wait_for_feedback(task_id)
        )

    def _cancel_feedback_waiter(self, task_id: str) -> None:
        waiter = self._pending_waiters.pop(task_id, None)
        if waiter is not None and waiter is not asyncio.current_task():
            waiter.cancel()

    def _start_cancel_waiter(self, task_id: str) -> None:
        self._cancel_cancel_waiter(task_id)
        self._cancel_waiters[task_id] = asyncio.create_task(
            self._wait_for_cancel(task_id)
        )

    def _cancel_cancel_waiter(self, task_id: str) -> None:
        waiter = self._cancel_waiters.pop(task_id, None)
        if waiter is not None and waiter is not asyncio.current_task():
            waiter.cancel()

    async def _finish_owned_task(self, task_id: str) -> None:
        self._cancel_cancel_waiter(task_id)
        await self._task_store.remove_owner(task_id)
        self._cancelled_tasks.discard(task_id)

    async def _cancel_local_task(self, task_id: str) -> None:
        self._cancelled_tasks.add(task_id)
        self._cancel_cancel_waiter(task_id)
        pending = self._pending_tasks.pop(task_id, None)
        receiver = self._active_receivers.pop(task_id, None)
        self._cancel_feedback_waiter(task_id)
        if pending is not None:
            await pending.receiver.queue.put(Shutdown())
        elif receiver is not None:
            await receiver.queue.put(Shutdown())
        await self._task_store.remove(task_id)
        await self._task_store.remove_owner(task_id)
        if receiver is None:
            self._cancelled_tasks.discard(task_id)

    async def _wait_for_cancel(self, task_id: str) -> None:
        waiter = asyncio.current_task()
        lease_refresh_ms = max(1, self._ttl_seconds() * 1000 // 2)
        try:
            while task_id in self._active_receivers or task_id in self._pending_tasks:
                payload = await self.app.broker.receive_reply(
                    _owner_cancel_subject(self._instance_id, task_id),
                    lease_refresh_ms,
                )
                if payload is not None:
                    await self._cancel_local_task(task_id)
                    return
                await self._task_store.save_owner(task_id, self._instance_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("A2A cancellation listener failed")
        finally:
            if self._cancel_waiters.get(task_id) is waiter:
                self._cancel_waiters.pop(task_id, None)

    async def _discard_pending_task(self, task_id: str) -> None:
        pending = self._pending_tasks.pop(task_id, None)
        if pending is not None:
            await pending.receiver.queue.put(Shutdown())
        await self._task_store.remove(task_id)

    async def _wait_for_feedback(self, task_id: str) -> None:
        waiter = asyncio.current_task()
        try:
            payload = await self.app.broker.receive_reply(
                _owner_reply_subject(self._instance_id, task_id),
                self._ttl_seconds() * 1000,
            )
            if payload is None:
                await self._discard_pending_task(task_id)
                await self._finish_owned_task(task_id)
                return
            pending = self._pending_tasks.get(task_id)
            if pending is None:
                return
            reply = json.loads(payload)
            await pending.receiver.queue.put(
                UserToAgentInteraction(
                    request_id=reply["request_id"], response=reply["response"]
                )
            )
            await self._relay_until_pause(task_id, pending, reply["relay_topic"])
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("A2A feedback owner failed")
            await self._discard_pending_task(task_id)
            await self._finish_owned_task(task_id)
        finally:
            if self._pending_waiters.get(task_id) is waiter:
                self._pending_waiters.pop(task_id, None)

    async def _relay_until_pause(
        self, task_id: str, pending: PendingA2ATask, relay_topic: str
    ) -> None:
        async for msg in pending.response_stream:
            if task_id in self._cancelled_tasks:
                await self._finish_owned_task(task_id)
                return
            if msg.operation == AnswerOperation.ERROR:
                self._pending_tasks.pop(task_id, None)
                await self._finish_owned_task(task_id)
                await self.app.broker.publish(relay_topic, AgentAnswer(answer=msg))
                await self.app.broker.publish(relay_topic, AgentDone())
                return
            if msg.operation == AnswerOperation.AGENT_REQUEST and msg.feedback:
                self._pending_tasks[task_id] = PendingA2ATask(
                    context_id=pending.context_id,
                    feedback_id=msg.feedback.feedback_id,
                    request_id=msg.feedback.request_id,
                    receiver=pending.receiver,
                    response_stream=pending.response_stream,
                )
                await self._task_store.save_owner(task_id, self._instance_id)
                await self._task_store.save_pending(
                    PendingTaskRecord(
                        task_id=task_id,
                        context_id=pending.context_id,
                        feedback_id=msg.feedback.feedback_id,
                        request_id=msg.feedback.request_id,
                        owner_instance_id=self._instance_id,
                    )
                )
                self._start_feedback_waiter(task_id)
                await asyncio.sleep(0)
                await self.app.broker.publish(relay_topic, AgentAnswer(answer=msg))
                return
            if msg.operation == AnswerOperation.DONE:
                self._pending_tasks.pop(task_id, None)
                await self._task_store.remove(task_id)
                await self._finish_owned_task(task_id)
                await self.app.broker.publish(relay_topic, AgentDone())
                return
            await self.app.broker.publish(relay_topic, AgentAnswer(answer=msg))

        if task_id in self._cancelled_tasks:
            await self._finish_owned_task(task_id)
            return
        await self._discard_pending_task(task_id)
        await self._finish_owned_task(task_id)
        await self.app.broker.publish(
            relay_topic,
            AgentAnswer(
                answer=AragAnswer(
                    operation=AnswerOperation.ERROR,
                    exception=ARAGException(
                        detail="Hyperforge response stream ended unexpectedly"
                    ),
                )
            ),
        )
        await self.app.broker.publish(relay_topic, AgentDone())

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or uuid4().hex
        context_id = context.context_id or uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)
        owner = await self._task_store.get_owner(task_id)
        if isinstance(owner, str) and owner and owner != self._instance_id:
            await self.app.broker.send_reply(
                _owner_cancel_subject(owner, task_id), "cancel"
            )
        else:
            await self._cancel_local_task(task_id)
        await updater.cancel()
