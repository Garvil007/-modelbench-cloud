"""store benchmark result metadata as jsonb, as the models declare

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-28 20:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

revision: str = "f6a7b8c9d0e1"
down_revision: str | None = "e5f6a7b8c9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ("hardware_metadata", "raw_ttft_samples")


def _convert(target: str) -> None:
    for column in COLUMNS:
        op.execute(
            f"ALTER TABLE benchmark_results ALTER COLUMN {column} "
            f"TYPE {target} USING {column}::{target}"
        )


def upgrade() -> None:
    _convert("jsonb")


def downgrade() -> None:
    _convert("json")
