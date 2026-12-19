"""Entry point for the Hyperforge A2A gRPC server (``hyperforge-a2a-grpc``)."""


def run() -> None:  # pragma: no cover
    raise RuntimeError(
        "hyperforge no longer bundles a PostgreSQL backend. "
        "Use `agents-a2a-grpc` or call `hyperforge.a2a.server.serve(settings, agent_manager)` "
        "with an AgentManagerProtocol implementation."
    )


if __name__ == "__main__":  # pragma: no cover
    run()
