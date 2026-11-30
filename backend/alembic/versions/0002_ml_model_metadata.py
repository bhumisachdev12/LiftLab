"""Add metadata columns to ml_models table.

Revision ID: 0002_ml_model_metadata
Revises: 0001_initial_schema
Create Date: 2026-11-29 16:10:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_ml_model_metadata"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.add_column(
        "ml_models",
        sa.Column("session_id", sa.String(length=64), nullable=False, server_default="default"),
    )
    op.add_column(
        "ml_models",
        sa.Column(
            "dataset_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("datasets.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column(
        "ml_models",
        sa.Column("model_version", sa.String(length=32), nullable=False, server_default="1.0.0"),
    )
    op.add_column(
        "ml_models",
        sa.Column("training_config", JSONType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "ml_models",
        sa.Column("evaluation_metrics", JSONType, nullable=False, server_default="{}"),
    )
    op.create_index("ix_ml_models_session_id", "ml_models", ["session_id"])
    op.create_index("ix_ml_models_dataset_id", "ml_models", ["dataset_id"])


def downgrade() -> None:
    op.drop_index("ix_ml_models_dataset_id", table_name="ml_models")
    op.drop_index("ix_ml_models_session_id", table_name="ml_models")
    op.drop_column("ml_models", "evaluation_metrics")
    op.drop_column("ml_models", "training_config")
    op.drop_column("ml_models", "model_version")
    op.drop_column("ml_models", "dataset_id")
    op.drop_column("ml_models", "session_id")
