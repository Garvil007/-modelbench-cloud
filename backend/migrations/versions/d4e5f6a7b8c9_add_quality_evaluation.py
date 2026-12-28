"""add quality evaluation datasets, runs and responses

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-27 00:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, None] = "c3d4e5f6a7b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _id() -> sa.Column:
    return sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True)


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(
            name, sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        )
        for name in ("created_at", "updated_at")
    ]


def _fk(name: str, target: str, ondelete: str, nullable: bool = False) -> sa.Column:
    return sa.Column(
        name,
        postgresql.UUID(as_uuid=True),
        sa.ForeignKey(target, ondelete=ondelete),
        nullable=nullable,
    )


def upgrade() -> None:
    op.create_table(
        "evaluation_datasets",
        _id(),
        *_timestamps(),
        sa.Column("name", sa.String(length=255), nullable=False, unique=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("example_count", sa.Integer(), nullable=False),
        sa.Column("expected_output_count", sa.Integer(), nullable=False),
        sa.Column("reference_answer_count", sa.Integer(), nullable=False),
        sa.Column("structured_count", sa.Integer(), nullable=False),
    )
    op.create_index(
        "ix_evaluation_datasets_content_sha256", "evaluation_datasets", ["content_sha256"]
    )

    op.create_table(
        "evaluation_examples",
        _id(),
        _fk("dataset_id", "evaluation_datasets.id", "CASCADE"),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("expected_output", sa.Text(), nullable=True),
        sa.Column("reference_answer", sa.Text(), nullable=True),
        sa.Column("metadata", postgresql.JSONB(), nullable=True),
        sa.UniqueConstraint(
            "dataset_id", "position", name="uq_evaluation_examples_dataset_position"
        ),
    )

    op.create_table(
        "evaluation_runs",
        _id(),
        *_timestamps(),
        _fk("model_id", "models.id", "CASCADE"),
        _fk("inference_engine_id", "inference_engines.id", "RESTRICT"),
        _fk("dataset_id", "evaluation_datasets.id", "RESTRICT"),
        _fk("baseline_run_id", "evaluation_runs.id", "SET NULL", nullable=True),
        _fk("judge_engine_id", "inference_engines.id", "SET NULL", nullable=True),
        sa.Column("name", sa.String(length=255), nullable=True),
        sa.Column("quantization", sa.String(length=50), nullable=True),
        sa.Column("temperature", sa.Float(), nullable=False),
        sa.Column("top_p", sa.Float(), nullable=False),
        sa.Column("max_output_tokens", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("consistency_samples", sa.Integer(), nullable=False),
        sa.Column("semantic_enabled", sa.Boolean(), nullable=False),
        sa.Column(
            "status",
            postgresql.ENUM(name="job_status", create_type=False),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("current_phase", sa.String(length=20), nullable=True),
        sa.Column("total_examples", sa.Integer(), nullable=False),
        sa.Column("completed_examples", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("environment", postgresql.JSONB(), nullable=True),
        sa.Column("summary", postgresql.JSONB(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_evaluation_runs_dataset_id", "evaluation_runs", ["dataset_id"])
    op.create_index("ix_evaluation_runs_status", "evaluation_runs", ["status"])

    op.create_table(
        "evaluation_responses",
        _id(),
        _fk("run_id", "evaluation_runs.id", "CASCADE"),
        _fk("example_id", "evaluation_examples.id", "CASCADE"),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("response_text", sa.Text(), nullable=True),
        sa.Column("extra_samples", postgresql.JSONB(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("tokens_generated", sa.Integer(), nullable=True),
        sa.Column("finish_reason", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("outcome", sa.String(length=20), nullable=False),
        sa.Column("failure_reasons", postgresql.JSONB(), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.Column("judge", postgresql.JSONB(), nullable=True),
        sa.UniqueConstraint("run_id", "example_id", name="uq_evaluation_responses_run_example"),
    )
    op.create_index("ix_evaluation_responses_example_id", "evaluation_responses", ["example_id"])


def downgrade() -> None:
    op.drop_table("evaluation_responses")
    op.drop_table("evaluation_runs")
    op.drop_table("evaluation_examples")
    op.drop_table("evaluation_datasets")
