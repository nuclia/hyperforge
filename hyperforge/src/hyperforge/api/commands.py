from hyperforge import openapi
from hyperforge.api.v2 import router


def run():  # pragma: no cover
    raise RuntimeError(
        "hyperforge no longer bundles a PostgreSQL backend. "
        "Use `hyperforge-standalone` for local in-memory mode or run a "
        "storage-backed application (such as `agents-api`) that injects an "
        "AgentManagerProtocol into HTTPApplication."
    )


def extract_openapi():
    openapi.extract_openapi_command("arag", "ARAG API", router)
