"""store every timestamp with its time zone

Revision ID: a7b8c9d0e1f2
Revises: f6a7b8c9d0e1

"""

import sqlalchemy as sa
from alembic import op

revision = "a7b8c9d0e1f2"
down_revision = "f6a7b8c9d0e1"
branch_labels = None
depends_on = None

COLUMNS = [
    ("benchmark_jobs", "started_at", True),
    ("benchmark_jobs", "completed_at", True),
    ("benchmark_metrics", "recorded_at", False),
    ("benchmark_reports", "created_at", False),
    ("benchmark_results", "created_at", False),
    ("evaluation_results", "created_at", False),
]


def _alter(is_zoned: bool) -> None:
    # PostgreSQL converts with the session's time zone. The old values were
    # written with the same one, so no moment in time changes.
    for table, column, nullable in COLUMNS:
        op.alter_column(
            table,
            column,
            type_=sa.DateTime(timezone=is_zoned),
            existing_type=sa.DateTime(timezone=not is_zoned),
            existing_nullable=nullable,
        )


def upgrade() -> None:
    _alter(is_zoned=True)


def downgrade() -> None:
    _alter(is_zoned=False)
