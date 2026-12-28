"""add per-request samples and demo markers used by benchmark reports

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-28 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "e5f6a7b8c9d0"
down_revision: Union[str, None] = "d4e5f6a7b8c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

DEMO_TABLES = ("benchmark_jobs", "inference_engines")


def upgrade() -> None:
    op.add_column("benchmark_results", sa.Column("request_samples", postgresql.JSONB()))
    for table in DEMO_TABLES:
        op.add_column(
            table, sa.Column("is_demo", sa.Boolean(), server_default=sa.false(), nullable=False)
        )


def downgrade() -> None:
    for table in DEMO_TABLES:
        op.drop_column(table, "is_demo")
    op.drop_column("benchmark_results", "request_samples")
