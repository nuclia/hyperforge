from typing import TYPE_CHECKING, Any

from hyperforge.a2a.task_store import A2ATaskStore
from hyperforge.broker import Broker

if TYPE_CHECKING:
    from hyperforge.servers.models import A2AServerRecord


class A2AServerContext:
    """Lightweight application context passed to the interaction pipeline.

    ``hyperforge.api.v2.interaction.stream_response`` is typed against the
    ``HTTPApplication`` but only accesses ``settings``, ``agent_manager`` and
    ``broker`` at runtime. This holder duck-types those three attributes so the
    A2A gRPC and HTTP servers can reuse the exact same broker-driven interaction
    flow as the HTTP/WS API.
    """

    def __init__(
        self,
        settings: Any,
        agent_manager: Any,
        broker: Broker,
        task_store: A2ATaskStore,
        server_config: "A2AServerRecord | None" = None,
    ):
        self.settings = settings
        self.agent_manager = agent_manager
        self.broker = broker
        self.task_store = task_store
        self.server_config = server_config
