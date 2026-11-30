"""Add compressed CSV bytes column to datasets for cross-container worker access.

Revision ID: 0004_dataset_csv_bytes
Revises: 0003_bandit_events
Create Date: 2026-11-29 16:40:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_dataset_csv_bytes"
down_revision: Union[str, None] = "0003_bandit_events"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "datasets",
        sa.Column("raw_csv_gzip", sa.LargeBinary(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("datasets", "raw_csv_gzip")
