from importlib.metadata import version
from typing import Optional

import sentry_sdk
from nucliadb_telemetry.fastapi import application_metrics
from nucliadb_telemetry.utils import setup_telemetry
from opentelemetry.sdk.trace import TracerProvider
from sentry_sdk.integrations.excepthook import ExcepthookIntegration

from hyperforge.agent_manager import AgentManagerProtocol
from hyperforge.broker.redis import RedisBroker
from hyperforge.server import SERVICE_NAME
from hyperforge.server.cache import ValkeyCache
from hyperforge.server.session import SessionManager
from hyperforge.server.settings import Settings


def set_sentry(zone: str, environment: str, sentry_url: str):
    sentry_exception = ExcepthookIntegration(always_run=True)
    sentry_sdk.init(
        release=version("hyperforge"),
        environment=environment,
        dsn=sentry_url,
        integrations=[sentry_exception],
    )
    sentry_sdk.set_tag("zone", zone)


async def run_metrics_server(port: int):
    import uvicorn

    config = uvicorn.Config(
        application_metrics, host="0.0.0.0", port=port, log_level="info"
    )
    server = uvicorn.Server(config)
    await server.serve()


async def run_server(
    settings: Settings,
    tracer: Optional[TracerProvider],
    agent_manager: AgentManagerProtocol,
) -> SessionManager:
    if tracer:
        await setup_telemetry(SERVICE_NAME)
    # Connect to Valkey
    broker = RedisBroker.from_url(
        url=settings.valkey_url,
        activate_subject=settings.activate_subject,
        keepalive_ms=int(settings.pubsub_keepalive_seconds * 1000),
        cluster_mode=settings.valkey_cluster_mode,
        stream_ttl_seconds=settings.pubsub_stream_ttl_seconds,
    )

    await agent_manager.initialize()

    session = SessionManager(
        settings=settings,
        broker=broker,
        agent_manager=agent_manager,
        cache=ValkeyCache(broker._client),
    )

    return session


def run():  # pragma: no cover
    raise RuntimeError(
        "hyperforge no longer bundles a PostgreSQL backend. "
        "Use `hyperforge-standalone` for local in-memory mode or run a "
        "storage-backed server (such as `agents-server`) that injects an "
        "AgentManagerProtocol into run_server()."
    )
