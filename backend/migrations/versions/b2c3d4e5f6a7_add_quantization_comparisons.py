"""add quantization comparisons and results tables

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-12-27 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "quantization_comparisons",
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
        sa.Column("quantization_methods", postgresql.JSONB(), nullable=False),
        sa.Column("baseline_quantization", sa.String(length=50), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("num_requests", sa.Integer(), nullable=False, server_default="10"),
        sa.Column("max_output_tokens", sa.Integer(), nullable=False, server_default="256"),
        sa.Column("temperature", sa.Float(), nullable=False, server_default="0.7"),
        sa.Column("prompt_dataset", sa.String(length=50), nullable=False, server_default="general"),
        sa.Column("run_quality_eval", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("current_quantization", sa.String(length=50), nullable=True),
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
    op.create_index(
        "ix_quantization_comparisons_status", "quantization_comparisons", ["status"]
    )

    op.add_column(
        "benchmark_jobs",
        sa.Column(
            "quantization_comparison_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("quantization_comparisons.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    op.create_index(
        "ix_benchmark_jobs_quantization_comparison_id",
        "benchmark_jobs",
        ["quantization_comparison_id"],
    )

    op.create_table(
        "quantization_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_jobs.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("quantization_method", sa.String(length=50), nullable=False),
        sa.Column("supported", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("skip_reason", sa.Text(), nullable=True),
        sa.Column("model_load_time_seconds", sa.Float(), nullable=True),
        sa.Column("gpu_memory_mb", sa.Float(), nullable=True),
        sa.Column("peak_gpu_memory_mb", sa.Float(), nullable=True),
        sa.Column("model_size_disk_gb", sa.Float(), nullable=True),
        sa.Column("quality_score", sa.Float(), nullable=True),
        sa.Column("quality_details", postgresql.JSONB(), nullable=True),
        sa.Column("hardware_metadata", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_table("quantization_results")
    op.drop_index("ix_benchmark_jobs_quantization_comparison_id", table_name="benchmark_jobs")
    op.drop_column("benchmark_jobs", "quantization_comparison_id")
    op.drop_index("ix_quantization_comparisons_status", table_name="quantization_comparisons")
    op.drop_table("quantization_comparisons")
