"""count how often a worker started each run

Revision ID: b8c9d0e1f2a3
Revises: a7b8c9d0e1f2

"""

import sqlalchemy as sa
from alembic import op

revision = "b8c9d0e1f2a3"
down_revision = "a7b8c9d0e1f2"
branch_labels = None
depends_on = None

TABLES = ("benchmark_jobs", "load_tests", "quantization_comparisons", "evaluation_runs")


def upgrade() -> None:
    for table in TABLES:
        # A constant default does not rewrite the table.
        op.add_column(
            table, sa.Column("attempt", sa.Integer(), nullable=False, server_default="0")
        )


def downgrade() -> None:
    for table in reversed(TABLES):
        op.drop_column(table, "attempt")
