"""Add MCP Servers and A2A Servers tables.

Revision ID: a7c9e1d4b820
Revises: 51b3f946d0a1
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a7c9e1d4b820"
down_revision: Union[str, None] = "51b3f946d0a1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    json_type = postgresql.JSONB(astext_type=sa.Text())

    op.create_table(
        "mcp_servers",
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=True),
        sa.Column("instructions", sa.Text(), nullable=True),
        sa.Column("version", sa.String(), server_default="1.0.0", nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column(
            "parameters",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("account", "server_id"),
    )
    op.create_index("ix_mcp_servers_account", "mcp_servers", ["account"])
    op.create_index("ix_mcp_servers_server_id", "mcp_servers", ["server_id"])

    op.create_table(
        "mcp_server_prompts",
        sa.Column(
            "id",
            postgresql.UUID(),
            server_default=sa.text("uuid_generate_v4()"),
            nullable=False,
        ),
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("arguments", json_type, nullable=True),
        sa.Column("icons", json_type, nullable=True),
        sa.Column("meta", json_type, nullable=True),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["account", "server_id"],
            ["mcp_servers.account", "mcp_servers.server_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "account", "server_id", "name", name="uq_mcp_server_prompts_name"
        ),
    )
    op.create_index("ix_mcp_server_prompts_account", "mcp_server_prompts", ["account"])
    op.create_index(
        "ix_mcp_server_prompts_server_id", "mcp_server_prompts", ["server_id"]
    )

    op.create_table(
        "mcp_server_drivers",
        sa.Column(
            "id",
            postgresql.UUID(),
            server_default=sa.text("uuid_generate_v4()"),
            nullable=False,
        ),
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("driver", sa.String(), nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("identifier", sa.String(), nullable=False),
        sa.Column("config", json_type, nullable=False),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["account", "server_id"],
            ["mcp_servers.account", "mcp_servers.server_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "account",
            "server_id",
            "identifier",
            name="uq_mcp_server_drivers_identifier",
        ),
    )
    op.create_index("ix_mcp_server_drivers_account", "mcp_server_drivers", ["account"])
    op.create_index(
        "ix_mcp_server_drivers_server_id", "mcp_server_drivers", ["server_id"]
    )

    op.create_table(
        "mcp_server_toolkits",
        sa.Column(
            "id",
            postgresql.UUID(),
            server_default=sa.text("uuid_generate_v4()"),
            nullable=False,
        ),
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("namespace", sa.String(), nullable=False),
        sa.Column("toolkit", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=True),
        sa.Column("source_agent_id", sa.String(), nullable=True),
        sa.Column(
            "config",
            json_type,
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("enabled_tools", json_type, nullable=True),
        sa.Column(
            "disabled_tools",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["account", "server_id"],
            ["mcp_servers.account", "mcp_servers.server_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "account",
            "server_id",
            "namespace",
            name="uq_mcp_server_toolkits_namespace",
        ),
    )
    op.create_index(
        "ix_mcp_server_toolkits_account", "mcp_server_toolkits", ["account"]
    )
    op.create_index(
        "ix_mcp_server_toolkits_server_id", "mcp_server_toolkits", ["server_id"]
    )

    op.create_table(
        "mcp_server_agent_tools",
        sa.Column(
            "id",
            postgresql.UUID(),
            server_default=sa.text("uuid_generate_v4()"),
            nullable=False,
        ),
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("tool_name", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), server_default="", nullable=False),
        sa.Column("agent_id", sa.String(), nullable=False),
        sa.Column("parameters", json_type, nullable=True),
        sa.Column("input_schema", json_type, nullable=True),
        sa.Column("question_template", sa.Text(), nullable=True),
        sa.Column("context_mapping", sa.String(), server_default="all", nullable=False),
        sa.Column(
            "context_parameters",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "session_mode", sa.String(), server_default="mcp_session", nullable=False
        ),
        sa.Column("fixed_session_id", sa.String(), nullable=True),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["account", "server_id"],
            ["mcp_servers.account", "mcp_servers.server_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["account", "agent_id"],
            ["harness_agents.account", "harness_agents.agent_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "account",
            "server_id",
            "tool_name",
            name="uq_mcp_server_agent_tools_name",
        ),
    )
    op.create_index(
        "ix_mcp_server_agent_tools_account", "mcp_server_agent_tools", ["account"]
    )
    op.create_index(
        "ix_mcp_server_agent_tools_server_id",
        "mcp_server_agent_tools",
        ["server_id"],
    )

    op.create_table(
        "a2a_servers",
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("description", sa.Text(), server_default="", nullable=False),
        sa.Column("version", sa.String(), server_default="1.0.0", nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column(
            "provider_organization",
            sa.String(),
            server_default="Nuclia",
            nullable=False,
        ),
        sa.Column(
            "provider_url",
            sa.String(),
            server_default="https://nuclia.com",
            nullable=False,
        ),
        sa.Column(
            "default_input_modes",
            json_type,
            server_default=sa.text("'[\"text/plain\"]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "default_output_modes",
            json_type,
            server_default=sa.text("'[\"text/plain\"]'::jsonb"),
            nullable=False,
        ),
        sa.Column("default_skill_id", sa.String(), nullable=True),
        sa.Column(
            "allowed_forwarded_headers",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("account", "server_id"),
    )
    op.create_index("ix_a2a_servers_account", "a2a_servers", ["account"])
    op.create_index("ix_a2a_servers_server_id", "a2a_servers", ["server_id"])

    op.create_table(
        "a2a_server_skills",
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("server_id", sa.String(), nullable=False),
        sa.Column("skill_id", sa.String(), nullable=False),
        sa.Column("agent_id", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "tags",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "examples",
            json_type,
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "input_modes",
            json_type,
            server_default=sa.text("'[\"text/plain\"]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "output_modes",
            json_type,
            server_default=sa.text("'[\"text/plain\"]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "default_arguments",
            json_type,
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("enabled", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created", sa.DateTime(), nullable=True),
        sa.Column("modified", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(
            ["account", "server_id"],
            ["a2a_servers.account", "a2a_servers.server_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["account", "agent_id"],
            ["harness_agents.account", "harness_agents.agent_id"],
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("account", "server_id", "skill_id"),
    )
    op.create_index("ix_a2a_server_skills_account", "a2a_server_skills", ["account"])
    op.create_index(
        "ix_a2a_server_skills_server_id", "a2a_server_skills", ["server_id"]
    )


def downgrade() -> None:
    op.drop_table("a2a_server_skills")
    op.drop_table("a2a_servers")
    op.drop_table("mcp_server_agent_tools")
    op.drop_table("mcp_server_toolkits")
    op.drop_table("mcp_server_drivers")
    op.drop_table("mcp_server_prompts")
    op.drop_table("mcp_servers")
