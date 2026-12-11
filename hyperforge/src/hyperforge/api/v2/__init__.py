from . import (
    agents,
    interaction,
    mcp_content,
    mcp_interaction,
    memory,
    oauth,
    procedural,
    prompt,
    schema,
    session,
    workflows,
)
from .router import router

for _module in (
    agents,
    workflows,
    prompt,
    session,
    interaction,
    mcp_interaction,
    memory,
    oauth,
    procedural,
    schema,
):
    router.include_router(_module.router)

__all__ = [
    "agents",
    "interaction",
    "mcp_content",
    "mcp_interaction",
    "memory",
    "oauth",
    "procedural",
    "prompt",
    "router",
    "schema",
    "session",
    "workflows",
]
