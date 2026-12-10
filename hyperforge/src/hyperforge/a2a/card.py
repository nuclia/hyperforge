"""Agent card construction for the Hyperforge A2A gRPC interface."""

from typing import Any, Optional

from a2a.types import a2a_pb2
from a2a.utils import TransportProtocol

from hyperforge.a2a.settings import A2ASettings
from hyperforge.agent_configurations import AgentConfiguration
from hyperforge.standalone.agent import StaticAgentManager


def _public_url(settings: A2ASettings) -> str:
    if settings.a2a_public_url:
        return settings.a2a_public_url
    if settings.a2a_tls_enabled:
        raise ValueError("A2A_PUBLIC_URL is required when A2A TLS is enabled")
    if settings.a2a_grpc_host in {"0.0.0.0", "::"}:
        raise ValueError(
            "A2A_PUBLIC_URL is required when A2A_GRPC_HOST is a wildcard address"
        )
    return f"{settings.a2a_grpc_host}:{settings.a2a_grpc_port}"


def skill_from_configuration(
    agent_id: str, config: AgentConfiguration
) -> a2a_pb2.AgentSkill:
    """Map a named agent configuration onto an A2A skill."""
    return a2a_pb2.AgentSkill(
        id=f"{agent_id}:{config.id}",
        name=config.name,
        description=config.description or config.name,
        tags=["hyperforge", "configuration", agent_id],
        input_modes=["text/plain"],
        output_modes=["text/plain"],
    )


async def build_agent_skills(
    agent_manager: Any, account: str, agent_id: str
) -> list[a2a_pb2.AgentSkill]:
    """Advertise a standalone agent or a hosted agent's named configurations."""
    if isinstance(agent_manager, StaticAgentManager):
        agent = await agent_manager.get_agent_config_basic(account, agent_id)
        name = agent.title or agent_id
        return [
            a2a_pb2.AgentSkill(
                id=agent_id,
                name=name,
                description=agent.description or name,
                tags=["hyperforge", agent_id],
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            )
        ]
    configurations = await agent_manager.list_configurations(
        account=account, agent_id=agent_id
    )
    return [skill_from_configuration(agent_id, config) for config in configurations]


def build_agent_card(
    settings: A2ASettings,
    skills: Optional[list[a2a_pb2.AgentSkill]] = None,
) -> a2a_pb2.AgentCard:
    """Build the A2A agent card advertised by the gRPC server.

    Callers without a configured agent may omit ``skills`` to create a generic
    card. The production server supplies the skills for the configured agent.
    """
    url = _public_url(settings)

    if skills is None:
        skills = [
            a2a_pb2.AgentSkill(
                id="ask",
                name="ask",
                description=(
                    "Ask a question to this Hyperforge agent. Optionally provide "
                    "'config_id' in the message metadata."
                ),
                tags=["hyperforge", "rag"],
                input_modes=["text/plain"],
                output_modes=["text/plain"],
            )
        ]

    card = a2a_pb2.AgentCard(
        name=settings.a2a_agent_name,
        description=settings.a2a_agent_description,
        version=settings.a2a_agent_version,
        provider=a2a_pb2.AgentProvider(organization="Nuclia", url="https://nuclia.com"),
        capabilities=a2a_pb2.AgentCapabilities(
            streaming=True,
            push_notifications=False,
            extended_agent_card=True,
        ),
        supported_interfaces=[
            a2a_pb2.AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.GRPC,
            )
        ],
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=skills,
    )
    if settings.a2a_auth_enabled:
        card.security_schemes["bearer"].CopyFrom(
            a2a_pb2.SecurityScheme(
                http_auth_security_scheme=a2a_pb2.HTTPAuthSecurityScheme(
                    scheme="bearer"
                )
            )
        )
        card.security_requirements.append(
            a2a_pb2.SecurityRequirement(schemes={"bearer": a2a_pb2.StringList()})
        )
    return card
