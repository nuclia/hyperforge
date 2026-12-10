"""Rename stored agent configuration identifiers without changing their values.

Revision ID: 0f3a5baed924
Revises: e9a4c2f7b103
"""

from alembic import op

revision = "0f3a5baed924"
down_revision = "e9a4c2f7b103"
branch_labels = None
depends_on = None

_CONFIGURATIONS = "harness_agent_configurations"
_TOOLKITS = "agent_configuration_toolkits"
_RELATED_TABLES = (
    "procedural_graphs",
    "procedural_graph_versions",
    "procedural_evolution_runs",
    "harness_audit_episodes",
    "harness_audit_decisions",
)
_INDEX_RENAMES = (
    *(
        (f"ix_retrieval_agent_workflow_{column}", f"ix_{_CONFIGURATIONS}_{column}")
        for column in ("account", "agent_id", "is_deleted", "deleted_at")
    ),
    ("ix_retrieval_agent_workflow_workflow_id", f"ix_{_CONFIGURATIONS}_config_id"),
    *(
        (f"ix_agent_workflow_toolkits_{column}", f"ix_{_TOOLKITS}_{column}")
        for column in ("account", "agent_id")
    ),
    ("ix_agent_workflow_toolkits_workflow_id", f"ix_{_TOOLKITS}_config_id"),
    *(
        (f"ix_{table}_workflow_id", f"ix_{table}_config_id")
        for table in _RELATED_TABLES
    ),
)


def _rename_a2a_setting(old: str, new: str) -> None:
    if op.get_context().dialect.name == "postgresql":
        op.execute(
            f"UPDATE {_TOOLKITS} SET config = (config - '{old}') || "
            f"jsonb_build_object('{new}', coalesce(config->'{new}', config->'{old}')) "
            f"WHERE toolkit = 'a2a' AND config ? '{old}'"
        )
    else:
        op.execute(
            f"UPDATE {_TOOLKITS} SET config = json_set(json_remove(config, '$.{old}'), "
            f"'$.{new}', coalesce(json_extract(config, '$.{new}'), json_extract(config, '$.{old}'))) "
            f"WHERE toolkit = 'a2a' AND json_type(config, '$.{old}') IS NOT NULL"
        )


def upgrade() -> None:
    op.rename_table("harness_workflows", _CONFIGURATIONS)
    op.rename_table("agent_workflow_toolkits", _TOOLKITS)
    for table in (_CONFIGURATIONS, _TOOLKITS, *_RELATED_TABLES):
        op.alter_column(table, "workflow_id", new_column_name="config_id")
    op.alter_column(_CONFIGURATIONS, "workflow_code", new_column_name="code")
    _rename_a2a_setting("remote_workflow_id", "remote_config_id")

    if op.get_context().dialect.name == "postgresql":
        for old, new in _INDEX_RENAMES:
            op.execute(f"ALTER INDEX IF EXISTS {old} RENAME TO {new}")
        op.execute(
            f"ALTER TABLE {_TOOLKITS} RENAME CONSTRAINT "
            "uq_agent_workflow_toolkits_namespace TO uq_agent_configuration_toolkits_namespace"
        )


def downgrade() -> None:
    if op.get_context().dialect.name == "postgresql":
        op.execute(
            f"ALTER TABLE {_TOOLKITS} RENAME CONSTRAINT "
            "uq_agent_configuration_toolkits_namespace TO uq_agent_workflow_toolkits_namespace"
        )
        for old, new in _INDEX_RENAMES:
            op.execute(f"ALTER INDEX IF EXISTS {new} RENAME TO {old}")

    _rename_a2a_setting("remote_config_id", "remote_workflow_id")
    op.alter_column(_CONFIGURATIONS, "code", new_column_name="workflow_code")
    for table in (_CONFIGURATIONS, _TOOLKITS, *_RELATED_TABLES):
        op.alter_column(table, "config_id", new_column_name="workflow_id")
    op.rename_table(_TOOLKITS, "agent_workflow_toolkits")
    op.rename_table(_CONFIGURATIONS, "harness_workflows")
