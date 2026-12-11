"""Thin helpers around the a2a-sdk gRPC client used by the A2A client agent."""

import ssl
import tempfile
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

import grpc
import httpx
from a2a.client import (
    A2ACardResolver,
    Client,
    ClientConfig,
    ClientFactory,
    create_client,
    minimal_agent_card,
)
from a2a.client.auth import AuthInterceptor, CredentialService
from a2a.client.client import ClientCallContext
from a2a.client.interceptors import ClientCallInterceptor
from a2a.types import a2a_pb2
from a2a.utils import TransportProtocol
from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict
from hyperforge.utils.http import SafeTransport, ensure_public_endpoint


@dataclass(frozen=True)
class RemoteFeedbackRequest:
    """Correlation data required to resume a remote A2A task."""

    task_id: str
    context_id: str
    feedback_id: str
    request_id: str
    question: str
    response_schema: Any
    agent_id: str = ""


@dataclass(frozen=True)
class RemoteAgentStep:
    module: str
    title: str
    reason: str
    value: str
    agent_path: str


class BearerCredentialService(CredentialService):
    def __init__(self, token: str) -> None:
        self._token = token.removeprefix("Bearer ").strip()

    async def get_credentials(
        self,
        security_scheme_name: str,
        context: ClientCallContext | None,
    ) -> str | None:
        return self._token if security_scheme_name == "bearer" else None


def _configure_bearer_auth(card: a2a_pb2.AgentCard) -> None:
    card.security_schemes["bearer"].CopyFrom(
        a2a_pb2.SecurityScheme(
            http_auth_security_scheme=a2a_pb2.HTTPAuthSecurityScheme(scheme="bearer")
        )
    )
    card.security_requirements.append(
        a2a_pb2.SecurityRequirement(schemes={"bearer": a2a_pb2.StringList()})
    )


def _auth_interceptors(authorization: str | None) -> list[ClientCallInterceptor]:
    if not authorization:
        return []
    return [AuthInterceptor(BearerCredentialService(authorization))]


class ResponseTextAccumulator:
    def __init__(self) -> None:
        self._messages: list[str] = []
        self._artifacts: dict[str, str] = {}

    def add(self, response: a2a_pb2.StreamResponse) -> None:
        which = response.WhichOneof("payload")
        if which == "message":
            self._messages.extend(extract_text_from_parts(response.message.parts))
        elif which == "artifact_update":
            update = response.artifact_update
            self._update_artifact(update.artifact, append=update.append)
        elif which == "status_update":
            self._add_terminal_status(response.status_update.status)
        elif which == "task":
            self._artifacts.clear()
            for artifact in response.task.artifacts:
                self._update_artifact(artifact, append=False)
            self._add_terminal_status(response.task.status)

    def _add_terminal_status(self, status: a2a_pb2.TaskStatus) -> None:
        if status.state in {
            a2a_pb2.TaskState.TASK_STATE_FAILED,
            a2a_pb2.TaskState.TASK_STATE_CANCELED,
        } and status.HasField("message"):
            self._messages.extend(extract_text_from_parts(status.message.parts))

    def _update_artifact(self, artifact: a2a_pb2.Artifact, append: bool) -> None:
        if artifact.name == "step":
            return
        artifact_id = artifact.artifact_id or f"name:{artifact.name}"
        text = "".join(extract_text_from_parts(artifact.parts))
        if append:
            self._artifacts[artifact_id] = self._artifacts.get(artifact_id, "") + text
        else:
            self._artifacts[artifact_id] = text

    def texts(self) -> list[str]:
        return [*self._messages, *(text for text in self._artifacts.values() if text)]


def dict_to_struct(data: dict[str, Any]) -> struct_pb2.Struct:
    struct = struct_pb2.Struct()
    struct.update(data)
    return struct


def _grpc_channel_factory(
    use_tls: bool,
    ca_certificate: str | None,
    client_certificate_chain: str | None,
    client_private_key: str | None,
):
    credentials = (
        grpc.ssl_channel_credentials(
            root_certificates=ca_certificate.encode() if ca_certificate else None,
            private_key=client_private_key.encode() if client_private_key else None,
            certificate_chain=(
                client_certificate_chain.encode() if client_certificate_chain else None
            ),
        )
        if use_tls
        else None
    )

    def channel_factory(target: str) -> grpc.aio.Channel:
        if use_tls:
            assert credentials is not None
            return grpc.aio.secure_channel(target, credentials)
        return grpc.aio.insecure_channel(target)

    return channel_factory


def build_grpc_client(
    source: str,
    use_tls: bool,
    ca_certificate: str | None = None,
    client_certificate_chain: str | None = None,
    client_private_key: str | None = None,
    authorization: str | None = None,
) -> Client:
    """Create an A2A gRPC client targeting ``source`` (host:port)."""

    config = ClientConfig(
        streaming=True,
        grpc_channel_factory=_grpc_channel_factory(
            use_tls,
            ca_certificate,
            client_certificate_chain,
            client_private_key,
        ),
        supported_protocol_bindings=[TransportProtocol.GRPC],
        accepted_output_modes=["text/plain"],
    )
    card = minimal_agent_card(source, [TransportProtocol.GRPC])
    if authorization:
        _configure_bearer_auth(card)
    return ClientFactory(config).create(card, _auth_interceptors(authorization))


def _create_http_client(
    source: str,
    ca_certificate: str | None,
    client_certificate_chain: str | None,
    client_private_key: str | None,
    allow_private_network_endpoints: bool,
) -> httpx.AsyncClient:
    if source.startswith("https://"):
        ssl_context = ssl.create_default_context(cadata=ca_certificate)
        if client_certificate_chain and client_private_key:
            with (
                tempfile.NamedTemporaryFile(mode="w") as certificate_file,
                tempfile.NamedTemporaryFile(mode="w") as private_key_file,
            ):
                certificate_file.write(client_certificate_chain)
                certificate_file.flush()
                private_key_file.write(client_private_key)
                private_key_file.flush()
                ssl_context.load_cert_chain(
                    certfile=certificate_file.name,
                    keyfile=private_key_file.name,
                )
        if allow_private_network_endpoints:
            return httpx.AsyncClient(verify=ssl_context)
        return httpx.AsyncClient(transport=SafeTransport(verify=ssl_context))
    if allow_private_network_endpoints:
        return httpx.AsyncClient()
    return httpx.AsyncClient(transport=SafeTransport())


async def fetch_agent_card(
    source: str,
    use_tls: bool,
    ca_certificate: str | None = None,
    client_certificate_chain: str | None = None,
    client_private_key: str | None = None,
    authorization: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    allow_private_network_endpoints: bool = False,
) -> a2a_pb2.AgentCard:
    """Discover the remote A2A ``AgentCard`` via HTTP well-known URL or gRPC ``GetExtendedAgentCard``."""
    if not allow_private_network_endpoints:
        await ensure_public_endpoint(source)

    if not source.startswith(("http://", "https://")):
        client = build_grpc_client(
            source,
            use_tls,
            ca_certificate,
            client_certificate_chain,
            client_private_key,
            authorization,
        )
        try:
            return await client.get_extended_agent_card(
                a2a_pb2.GetExtendedAgentCardRequest()
            )
        finally:
            await client.close()

    owns_http_client = http_client is None
    if http_client is None:
        http_client = _create_http_client(
            source,
            ca_certificate,
            client_certificate_chain,
            client_private_key,
            allow_private_network_endpoints,
        )
    http_kwargs: dict[str, Any] | None = None
    if authorization:
        token = authorization.removeprefix("Bearer ").strip()
        http_kwargs = {"headers": {"Authorization": f"Bearer {token}"}}
    try:
        card = await A2ACardResolver(
            httpx_client=http_client,
            base_url=source,
        ).get_agent_card(http_kwargs=http_kwargs)
        if not allow_private_network_endpoints:
            for interface in card.supported_interfaces:
                await ensure_public_endpoint(interface.url)
        return card
    finally:
        if owns_http_client:
            await http_client.aclose()


async def build_a2a_client(
    source: str,
    use_tls: bool,
    ca_certificate: str | None = None,
    client_certificate_chain: str | None = None,
    client_private_key: str | None = None,
    authorization: str | None = None,
    http_client: httpx.AsyncClient | None = None,
    allow_private_network_endpoints: bool = False,
) -> Client:
    """Create an A2A client from either a gRPC address or an HTTP Agent Card URL."""
    if not allow_private_network_endpoints:
        await ensure_public_endpoint(source)
    if not source.startswith(("http://", "https://")):
        return build_grpc_client(
            source,
            use_tls,
            ca_certificate,
            client_certificate_chain,
            client_private_key,
            authorization,
        )

    owns_http_client = http_client is None
    if http_client is None:
        http_client = _create_http_client(
            source,
            ca_certificate,
            client_certificate_chain,
            client_private_key,
            allow_private_network_endpoints,
        )
    supported_protocol_bindings: list[str] = [
        TransportProtocol.JSONRPC,
        TransportProtocol.HTTP_JSON,
        TransportProtocol.GRPC,
    ]
    try:
        card = await A2ACardResolver(
            httpx_client=http_client,
            base_url=source,
        ).get_agent_card()
        if not allow_private_network_endpoints:
            for interface in card.supported_interfaces:
                await ensure_public_endpoint(interface.url)
        selected_protocol = next(
            (
                interface.protocol_binding
                for interface in card.supported_interfaces
                if interface.protocol_binding in supported_protocol_bindings
            ),
            None,
        )
        client = await create_client(
            agent=card,
            client_config=ClientConfig(
                streaming=True,
                httpx_client=http_client,
                grpc_channel_factory=_grpc_channel_factory(
                    use_tls,
                    ca_certificate,
                    client_certificate_chain,
                    client_private_key,
                ),
                supported_protocol_bindings=supported_protocol_bindings,
                accepted_output_modes=["text/plain"],
            ),
            interceptors=_auth_interceptors(authorization),
        )
        if selected_protocol == TransportProtocol.GRPC and owns_http_client:
            await http_client.aclose()
        return client
    except Exception:
        if owns_http_client:
            await http_client.aclose()
        raise


def build_message(question: str) -> a2a_pb2.Message:
    return a2a_pb2.Message(
        message_id=uuid4().hex,
        role=a2a_pb2.Role.ROLE_USER,
        parts=[a2a_pb2.Part(text=question)],
    )


def build_send_request(
    question: str, metadata: Optional[dict[str, Any]] = None
) -> a2a_pb2.SendMessageRequest:
    request = a2a_pb2.SendMessageRequest(message=build_message(question))
    if metadata:
        request.metadata.CopyFrom(dict_to_struct(metadata))
    return request


def build_feedback_request(
    response: str, feedback: RemoteFeedbackRequest
) -> a2a_pb2.SendMessageRequest:
    """Build a reply to an ``input-required`` task without changing its routing."""
    request = build_send_request(response, {"feedback_id": feedback.feedback_id})
    request.message.task_id = feedback.task_id
    request.message.context_id = feedback.context_id
    return request


def _feedback_from_status(
    task_id: str, context_id: str, status: a2a_pb2.TaskStatus
) -> RemoteFeedbackRequest | None:
    if status.state != a2a_pb2.TaskState.TASK_STATE_INPUT_REQUIRED:
        return None
    if not task_id or not context_id or not status.HasField("message"):
        raise ValueError("Malformed A2A input-required event")

    message = status.message
    feedback_id = message.metadata.fields.get("feedback_id")
    request_id = message.metadata.fields.get("request_id")
    response_schema = message.metadata.fields.get("response_schema")
    agent_id = message.metadata.fields.get("agent_id")
    question = "\n".join(extract_text_from_parts(message.parts)).strip()
    if (
        feedback_id is None
        or not feedback_id.string_value
        or request_id is None
        or not request_id.string_value
        or response_schema is None
        or not question
    ):
        raise ValueError("Malformed A2A input-required feedback metadata")

    return RemoteFeedbackRequest(
        task_id=task_id,
        context_id=context_id,
        feedback_id=feedback_id.string_value,
        request_id=request_id.string_value,
        question=question,
        response_schema=MessageToDict(response_schema),
        agent_id=agent_id.string_value if agent_id is not None else "",
    )


def extract_feedback_request(
    response: a2a_pb2.StreamResponse,
) -> RemoteFeedbackRequest | None:
    """Extract an A2A ``input-required`` request from a streamed response."""
    which = response.WhichOneof("payload")
    if which == "status_update":
        update = response.status_update
        return _feedback_from_status(update.task_id, update.context_id, update.status)
    if which == "task":
        task = response.task
        return _feedback_from_status(task.id, task.context_id, task.status)
    return None


def raise_for_terminal_task_error(response: a2a_pb2.StreamResponse) -> None:
    """Raise a local error when the remote task has failed or been cancelled."""
    which = response.WhichOneof("payload")
    if which == "status_update":
        status = response.status_update.status
    elif which == "task":
        status = response.task.status
    else:
        return

    terminal_states = {
        a2a_pb2.TaskState.TASK_STATE_FAILED,
        a2a_pb2.TaskState.TASK_STATE_CANCELED,
        a2a_pb2.TaskState.TASK_STATE_REJECTED,
        a2a_pb2.TaskState.TASK_STATE_AUTH_REQUIRED,
    }
    if status.state not in terminal_states:
        return

    detail = "Remote A2A task failed"
    if status.HasField("message"):
        text = "\n".join(extract_text_from_parts(status.message.parts)).strip()
        if text:
            detail = text
    raise ValueError(detail)


def extract_text_from_parts(parts: Any) -> list[str]:
    texts: list[str] = []
    for part in parts:
        if part.text:
            texts.append(part.text)
    return texts


def collect_text_from_stream_response(response: a2a_pb2.StreamResponse) -> list[str]:
    """Pull human-facing text out of a single A2A stream response event."""
    accumulator = ResponseTextAccumulator()
    accumulator.add(response)
    return accumulator.texts()


def extract_steps_from_stream_response(
    response: a2a_pb2.StreamResponse,
) -> list[RemoteAgentStep]:
    which = response.WhichOneof("payload")
    if which == "artifact_update":
        artifacts = iter([response.artifact_update.artifact])
    elif which == "task":
        artifacts = iter(response.task.artifacts)
    else:
        artifacts = iter([])

    steps = []
    for artifact in artifacts:
        if artifact.name != "step":
            continue
        metadata = MessageToDict(artifact.metadata)
        steps.append(
            RemoteAgentStep(
                module=str(metadata.get("module", "")),
                title=str(metadata.get("title", "")),
                reason=str(metadata.get("reason", "")),
                value=str(metadata.get("value", "")),
                agent_path=str(metadata.get("agent_path", "")),
            )
        )
    return steps
