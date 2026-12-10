from . import (
    agents,
    configurations,
    interaction,
    mcp_content,
    mcp_interaction,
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
    memory,
    oauth,
    procedural,
    schema,
):
    router.include_router(_module.router)

router.include_router(interaction.hosted_router)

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
    "configurations",
]
