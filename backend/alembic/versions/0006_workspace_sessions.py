"""Add workspace_sessions table for server-validated signed session tokens.

Revision ID: 0006_workspace_sessions
Revises: 0005_rate_limit_events
Create Date: 2026-11-30 15:10:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_workspace_sessions"
down_revision: Union[str, None] = "0005_rate_limit_events"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "workspace_sessions",
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("session_id"),
    )
    op.create_index(
        "ix_workspace_sessions_token_hash",
        "workspace_sessions",
        ["token_hash"],
        unique=False,
    )
    op.create_index(
        "ix_workspace_sessions_expires_at",
        "workspace_sessions",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_workspace_sessions_expires_at", table_name="workspace_sessions")
    op.drop_index("ix_workspace_sessions_token_hash", table_name="workspace_sessions")
    op.drop_table("workspace_sessions")
