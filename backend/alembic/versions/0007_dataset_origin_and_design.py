"""add dataset_origin and experiment_design to datasets

Revision ID: 0007_dataset_origin_and_design
Revises: 0006_workspace_sessions
Create Date: 2026-11-30 19:05:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = "0007_dataset_origin_and_design"
down_revision = "0006_workspace_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "datasets",
        sa.Column(
            "dataset_origin",
            sa.String(length=32),
            nullable=False,
            server_default="real",
        ),
    )
    op.add_column(
        "datasets",
        sa.Column(
            "experiment_design",
            sa.String(length=32),
            nullable=False,
            server_default="not_applicable",
        ),
    )

    op.execute(
        """
        UPDATE datasets
        SET dataset_origin = CASE
            WHEN source_type = 'synthetic_demo' THEN 'synthetic'
            WHEN source_type = 'bundled_sample' THEN 'real'
            ELSE 'real'
        END,
        experiment_design = CASE
            WHEN study_design = 'randomized' THEN 'randomized'
            WHEN study_design = 'sequential' THEN 'randomized'
            WHEN study_design = 'observational' THEN 'observational'
            ELSE 'not_applicable'
        END
        """
    )


def downgrade() -> None:
    op.drop_column("datasets", "experiment_design")
    op.drop_column("datasets", "dataset_origin")
