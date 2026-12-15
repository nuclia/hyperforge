"""Agent card construction for Hyperforge A2A gRPC and HTTP interfaces."""

from typing import TYPE_CHECKING, Any, Optional

from a2a.types import a2a_pb2
from a2a.utils import TransportProtocol

from hyperforge.a2a.settings import A2ASettings
from hyperforge.db import exceptions

if TYPE_CHECKING:
    from hyperforge.servers.models import A2AServerRecord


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


async def build_agent_skills(
    agent_manager: Any, account: str, agent_id: str
) -> list[a2a_pb2.AgentSkill]:
    """Expose a single agent as one A2A skill."""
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


async def build_a2a_server_skills(
    agent_manager: Any,
    account: str,
    record: "A2AServerRecord",
) -> list[a2a_pb2.AgentSkill]:
    """Build A2A AgentSkills for all enabled agent skills on an A2AServerRecord."""
    skills: list[a2a_pb2.AgentSkill] = []
    for skill_cfg in record.skills:
        if not skill_cfg.enabled:
            continue
        fallback_title = skill_cfg.id
        fallback_desc = skill_cfg.name or skill_cfg.id
        if not skill_cfg.name or not skill_cfg.description:
            try:
                basic = await agent_manager.get_agent_config_basic(
                    account, skill_cfg.agent_id
                )
                fallback_title = basic.title or skill_cfg.agent_id
                fallback_desc = basic.description or fallback_title
            except exceptions.NotFoundError:
                pass
        name = skill_cfg.name or fallback_title
        description = skill_cfg.description or fallback_desc
        tags = (
            list(skill_cfg.tags)
            if skill_cfg.tags
            else ["hyperforge", skill_cfg.agent_id]
        )
        skills.append(
            a2a_pb2.AgentSkill(
                id=skill_cfg.id,
                name=name,
                description=description,
                tags=tags,
                examples=list(skill_cfg.examples),
                input_modes=list(skill_cfg.input_modes or record.default_input_modes),
                output_modes=list(
                    skill_cfg.output_modes or record.default_output_modes
                ),
            )
        )
    return skills


def build_a2a_server_card(
    record: "A2AServerRecord",
    skills: list[a2a_pb2.AgentSkill],
    *,
    interface_url: str,
    protocol_binding: str = TransportProtocol.JSONRPC,
    auth_enabled: bool = False,
) -> a2a_pb2.AgentCard:
    """Build the A2A AgentCard advertised by a configured A2AServerRecord."""
    card = a2a_pb2.AgentCard(
        name=record.name,
        description=record.description or record.name,
        version=record.version,
        provider=a2a_pb2.AgentProvider(
            organization=record.provider_organization,
            url=record.provider_url,
        ),
        capabilities=a2a_pb2.AgentCapabilities(
            streaming=True,
            push_notifications=False,
            extended_agent_card=True,
        ),
        supported_interfaces=[
            a2a_pb2.AgentInterface(
                url=interface_url,
                protocol_binding=protocol_binding,
            )
        ],
        default_input_modes=list(record.default_input_modes or ["text/plain"]),
        default_output_modes=list(record.default_output_modes or ["text/plain"]),
        skills=skills,
    )
    if auth_enabled:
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
                description="Ask a question to this Hyperforge agent.",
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
