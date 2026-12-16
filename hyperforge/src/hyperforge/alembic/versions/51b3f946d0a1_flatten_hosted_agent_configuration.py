"""Move execution settings onto the agent.

Revision ID: 51b3f946d0a1
Revises: 0f3a5baed924
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "51b3f946d0a1"
down_revision = "0f3a5baed924"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM harness_agent_configurations WHERE config_id <> 'default') THEN
                RAISE EXCEPTION 'Move non-default configurations to separate agents or purge them before flattening';
            END IF;
            IF EXISTS (SELECT 1 FROM agent_configuration_toolkits
                       WHERE toolkit = 'a2a' AND config->>'remote_config_id' NOT IN ('', 'default')) THEN
                RAISE EXCEPTION 'Point A2A toolkits at separate remote agents before flattening';
            END IF;
        END $$
    """)
    op.add_column(
        "harness_agents",
        sa.Column("execution_mode", sa.String(), server_default="loop", nullable=False),
    )
    op.add_column(
        "harness_agents",
        sa.Column(
            "harness_config",
            JSONB,
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column("harness_agents", sa.Column("code", sa.Text()))
    op.add_column("harness_agents", sa.Column("mcp", JSONB))
    op.execute("""
        UPDATE harness_agents AS agent
        SET execution_mode = config.execution_mode,
            harness_config = config.harness_config - 'system_prompt',
            instructions = COALESCE(NULLIF(config.harness_config->>'system_prompt', ''), agent.instructions),
            code = config.code,
            description = COALESCE(NULLIF(config.description, ''), agent.description),
            rules = jsonb_build_object('rules',
                COALESCE(agent.rules->'rules', '[]'::jsonb) || COALESCE(config.rules->'rules', '[]'::jsonb)),
            mcp = jsonb_build_object('tool_name', COALESCE(NULLIF(config.name, ''), 'default'),
                'description', config.description,
                'input_schema', jsonb_build_object('type', 'object',
                    'properties', COALESCE(config.parameters, '{"query":{"type":"string","description":"User question"}}'::jsonb),
                    'required', COALESCE(config.required, '[]'::jsonb)))
        FROM harness_agent_configurations AS config
        WHERE (agent.account, agent.agent_id) = (config.account, config.agent_id)
    """)
    op.execute("""
        DO $$ DECLARE fk record; BEGIN
            FOR fk IN SELECT conrelid::regclass AS parent, conname FROM pg_constraint
                WHERE contype = 'f' AND confrelid = 'harness_agent_configurations'::regclass
            LOOP
                EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', fk.parent, fk.conname);
            END LOOP;
        END $$
    """)
    op.rename_table("agent_configuration_toolkits", "agent_toolkits")
    op.execute(
        "UPDATE agent_toolkits SET config = config - 'remote_config_id' WHERE toolkit = 'a2a'"
    )
    op.drop_column("agent_toolkits", "config_id")
    op.create_unique_constraint(
        "uq_agent_toolkits_namespace",
        "agent_toolkits",
        ["account", "agent_id", "namespace"],
    )
    op.create_foreign_key(
        "fk_agent_toolkits_agent",
        "agent_toolkits",
        "harness_agents",
        ["account", "agent_id"],
        ["account", "agent_id"],
        ondelete="CASCADE",
        onupdate="CASCADE",
    )
    op.create_foreign_key(
        "fk_procedural_graphs_agent",
        "procedural_graphs",
        "harness_agents",
        ["account", "agent_id"],
        ["account", "agent_id"],
        ondelete="CASCADE",
        onupdate="CASCADE",
    )
    op.drop_table("harness_agent_configurations")


def downgrade() -> None:
    raise NotImplementedError(
        "Agent settings and rules were merged; restore a pre-migration backup to downgrade"
    )
