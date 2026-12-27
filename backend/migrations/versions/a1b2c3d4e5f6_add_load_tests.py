"""add load tests table and queue wait metrics

Revision ID: a1b2c3d4e5f6
Revises: f1a2b3c4d5e6
Create Date: 2026-12-27 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "f1a2b3c4d5e6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "load_tests",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "model_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("models.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "inference_engine_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("inference_engines.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("name", sa.String(length=255), nullable=True),
        sa.Column("concurrency_levels", postgresql.JSONB(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("num_requests", sa.Integer(), nullable=False, server_default="10"),
        sa.Column("max_output_tokens", sa.Integer(), nullable=False, server_default="256"),
        sa.Column("temperature", sa.Float(), nullable=False, server_default="0.7"),
        sa.Column("prompt_dataset", sa.String(length=50), nullable=False, server_default="general"),
        sa.Column("current_concurrency", sa.Integer(), nullable=True),
        sa.Column(
            "status",
            postgresql.ENUM(name="job_status", create_type=False),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_load_tests_status", "load_tests", ["status"])

    op.add_column(
        "benchmark_jobs",
        sa.Column(
            "load_test_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("load_tests.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    op.create_index("ix_benchmark_jobs_load_test_id", "benchmark_jobs", ["load_test_id"])

    op.add_column(
        "benchmark_results",
        sa.Column("queue_wait_avg_ms", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.add_column(
        "benchmark_results",
        sa.Column("queue_wait_p95_ms", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.alter_column("benchmark_results", "queue_wait_avg_ms", server_default=None)
    op.alter_column("benchmark_results", "queue_wait_p95_ms", server_default=None)


def downgrade() -> None:
    op.drop_column("benchmark_results", "queue_wait_p95_ms")
    op.drop_column("benchmark_results", "queue_wait_avg_ms")
    op.drop_index("ix_benchmark_jobs_load_test_id", table_name="benchmark_jobs")
    op.drop_column("benchmark_jobs", "load_test_id")
    op.drop_index("ix_load_tests_status", table_name="load_tests")
    op.drop_table("load_tests")
