"""add benchmark engine metrics fields

Revision ID: f1a2b3c4d5e6
Revises: a53b0adc7bcd
Create Date: 2026-12-26 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f1a2b3c4d5e6"
down_revision: Union[str, None] = "a53b0adc7bcd"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "benchmark_jobs",
        sa.Column("num_requests", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "benchmark_jobs",
        sa.Column("max_output_tokens", sa.Integer(), nullable=False, server_default="256"),
    )
    op.add_column(
        "benchmark_jobs", sa.Column("temperature", sa.Float(), nullable=False, server_default="0.7")
    )
    op.add_column(
        "benchmark_jobs",
        sa.Column("prompt_dataset", sa.String(length=50), nullable=False, server_default="general"),
    )
    op.add_column(
        "benchmark_jobs",
        sa.Column("completed_requests", sa.Integer(), nullable=False, server_default="0"),
    )

    op.add_column(
        "benchmark_results",
        sa.Column("latency_p90_ms", sa.Float(), nullable=False, server_default="0.0"),
    )
    for name in ("ttft_avg_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p95_ms", "ttft_p99_ms"):
        op.add_column(
            "benchmark_results", sa.Column(name, sa.Float(), nullable=False, server_default="0.0")
        )
    op.add_column(
        "benchmark_results",
        sa.Column("requests_per_sec", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.add_column(
        "benchmark_results",
        sa.Column("total_tokens_per_sec", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.add_column(
        "benchmark_results",
        sa.Column("input_token_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column(
        "benchmark_results",
        sa.Column("error_rate", sa.Float(), nullable=False, server_default="0.0"),
    )
    op.add_column("benchmark_results", sa.Column("hardware_metadata", sa.JSON(), nullable=True))
    op.add_column("benchmark_results", sa.Column("raw_ttft_samples", sa.JSON(), nullable=True))

    for table, column in [
        ("benchmark_jobs", "num_requests"),
        ("benchmark_jobs", "max_output_tokens"),
        ("benchmark_jobs", "temperature"),
        ("benchmark_jobs", "prompt_dataset"),
        ("benchmark_jobs", "completed_requests"),
        ("benchmark_results", "latency_p90_ms"),
        ("benchmark_results", "ttft_avg_ms"),
        ("benchmark_results", "ttft_p50_ms"),
        ("benchmark_results", "ttft_p90_ms"),
        ("benchmark_results", "ttft_p95_ms"),
        ("benchmark_results", "ttft_p99_ms"),
        ("benchmark_results", "requests_per_sec"),
        ("benchmark_results", "total_tokens_per_sec"),
        ("benchmark_results", "input_token_count"),
        ("benchmark_results", "error_rate"),
    ]:
        op.alter_column(table, column, server_default=None)


def downgrade() -> None:
    op.drop_column("benchmark_results", "raw_ttft_samples")
    op.drop_column("benchmark_results", "hardware_metadata")
    op.drop_column("benchmark_results", "error_rate")
    op.drop_column("benchmark_results", "input_token_count")
    op.drop_column("benchmark_results", "total_tokens_per_sec")
    op.drop_column("benchmark_results", "requests_per_sec")
    for name in ("ttft_p99_ms", "ttft_p95_ms", "ttft_p90_ms", "ttft_p50_ms", "ttft_avg_ms"):
        op.drop_column("benchmark_results", name)
    op.drop_column("benchmark_results", "latency_p90_ms")

    op.drop_column("benchmark_jobs", "completed_requests")
    op.drop_column("benchmark_jobs", "prompt_dataset")
    op.drop_column("benchmark_jobs", "temperature")
    op.drop_column("benchmark_jobs", "max_output_tokens")
    op.drop_column("benchmark_jobs", "num_requests")
