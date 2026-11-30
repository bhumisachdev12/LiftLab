"""Add database-backed sliding-window rate_limit_events table for multi-process API rate limiting.

Revision ID: 0005_rate_limit_events
Revises: 0004_dataset_csv_bytes
Create Date: 2026-11-30 14:55:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_rate_limit_events"
down_revision: Union[str, None] = "0004_dataset_csv_bytes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "rate_limit_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("rate_key", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_rate_limit_events_key_created",
        "rate_limit_events",
        ["rate_key", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_rate_limit_events_key_created", table_name="rate_limit_events")
    op.drop_table("rate_limit_events")
