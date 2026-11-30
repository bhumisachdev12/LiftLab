"""Add bandit_events table for pull-level bandit event tracking.

Revision ID: 0003_bandit_events
Revises: 0002_ml_model_metadata
Create Date: 2026-11-29 16:25:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0003_bandit_events"
down_revision: Union[str, None] = "0002_ml_model_metadata"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "bandit_events",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("experiment_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("algorithm", sa.String(length=32), nullable=False),
        sa.Column("pull_number", sa.Integer(), nullable=False),
        sa.Column("selected_arm", sa.String(length=128), nullable=False),
        sa.Column("reward", sa.Integer(), nullable=False),
        sa.Column("propensity", sa.Float(), nullable=False),
        sa.Column("cumulative_reward", sa.Integer(), nullable=False),
        sa.Column("cumulative_regret", sa.Float(), nullable=True),
        sa.Column("arm_allocations_json", JSONType, nullable=False),
        sa.Column(
            "event_timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_bandit_events_run_id", "bandit_events", ["run_id"])
    op.create_index(
        "ix_bandit_events_run_algo_pull",
        "bandit_events",
        ["run_id", "algorithm", "pull_number"],
    )


def downgrade() -> None:
    op.drop_index("ix_bandit_events_run_algo_pull", table_name="bandit_events")
    op.drop_index("ix_bandit_events_run_id", table_name="bandit_events")
    op.drop_table("bandit_events")
