from . import (
    a2a_servers,
    agents,
    configurations,
    interaction,
    mcp_content,
    mcp_interaction,
    mcp_servers,
    memory,
    oauth,
    procedural,
    prompt,
    schema,
    session,
)
from .router import router

for _module in (
    agents,
    configurations,
    prompt,
    session,
    interaction,
    mcp_interaction,
    mcp_servers,
    a2a_servers,
    memory,
    oauth,
    procedural,
    schema,
):
    router.include_router(_module.router)

__all__ = [
    "a2a_servers",
    "agents",
    "interaction",
    "mcp_content",
    "mcp_interaction",
    "mcp_servers",
    "memory",
    "oauth",
    "procedural",
    "prompt",
    "router",
    "schema",
    "session",
    "configurations",
]
