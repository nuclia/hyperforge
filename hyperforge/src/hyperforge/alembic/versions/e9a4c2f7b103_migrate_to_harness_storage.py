"""Migrate database tables to unified Harness storage naming and drop legacy_stages_snapshot.

Revision ID: e9a4c2f7b103
Revises: d7f31b8e4c21
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e9a4c2f7b103"
down_revision: Union[str, None] = "d7f31b8e4c21"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.rename_table("retrieval_agent_config", "harness_agents")
    op.rename_table("retrieval_agent_workflow", "harness_workflows")
    op.rename_table("retrieval_agents_drivers", "harness_agent_drivers")
    op.rename_table("retrieval_agent_prompts", "harness_agent_prompts")
    op.drop_column("harness_workflows", "legacy_stages_snapshot")


def downgrade() -> None:
    bind = op.get_bind()
    json_type = (
        postgresql.JSONB(astext_type=sa.Text())
        if bind.dialect.name == "postgresql"
        else sa.JSON()
    )
    op.add_column(
        "harness_workflows",
        sa.Column("legacy_stages_snapshot", json_type, nullable=True),
    )
    op.rename_table("harness_agent_prompts", "retrieval_agent_prompts")
    op.rename_table("harness_agent_drivers", "retrieval_agents_drivers")
    op.rename_table("harness_workflows", "retrieval_agent_workflow")
    op.rename_table("harness_agents", "retrieval_agent_config")
