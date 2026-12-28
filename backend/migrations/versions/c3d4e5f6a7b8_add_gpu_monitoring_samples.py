"""add gpu monitoring samples table

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-12-27 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "c3d4e5f6a7b8"
down_revision: Union[str, None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "gpu_monitoring_samples",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "gpu_device_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("gpu_devices.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "benchmark_job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_jobs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "recorded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("gpu_utilization_percent", sa.Float(), nullable=True),
        sa.Column("gpu_memory_total_mb", sa.Float(), nullable=True),
        sa.Column("gpu_memory_used_mb", sa.Float(), nullable=True),
        sa.Column("gpu_memory_available_mb", sa.Float(), nullable=True),
        sa.Column("gpu_temperature_c", sa.Float(), nullable=True),
        sa.Column("power_watts", sa.Float(), nullable=True),
        sa.Column("cpu_percent", sa.Float(), nullable=True),
        sa.Column("cpu_memory_used_mb", sa.Float(), nullable=True),
        sa.Column("cpu_memory_total_mb", sa.Float(), nullable=True),
    )
    op.create_index(
        "ix_gpu_monitoring_samples_gpu_device_id", "gpu_monitoring_samples", ["gpu_device_id"]
    )
    op.create_index(
        "ix_gpu_monitoring_samples_benchmark_job_id",
        "gpu_monitoring_samples",
        ["benchmark_job_id"],
    )
    op.create_index(
        "ix_gpu_monitoring_samples_recorded_at", "gpu_monitoring_samples", ["recorded_at"]
    )
    op.create_index(
        "ix_gpu_monitoring_samples_device_recorded_at",
        "gpu_monitoring_samples",
        ["gpu_device_id", "recorded_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_gpu_monitoring_samples_device_recorded_at", table_name="gpu_monitoring_samples"
    )
    op.drop_index("ix_gpu_monitoring_samples_recorded_at", table_name="gpu_monitoring_samples")
    op.drop_index(
        "ix_gpu_monitoring_samples_benchmark_job_id", table_name="gpu_monitoring_samples"
    )
    op.drop_index("ix_gpu_monitoring_samples_gpu_device_id", table_name="gpu_monitoring_samples")
    op.drop_table("gpu_monitoring_samples")
