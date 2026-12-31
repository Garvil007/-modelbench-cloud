import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, UUIDPKMixin
from app.models.enums import JobStatus


class EvaluationDataset(UUIDPKMixin, TimestampMixin, Base):
    """An immutable set of prompts. Datasets are never edited, so every run
    against one saw the same content; `content_sha256` identifies that content
    across databases."""

    __tablename__ = "evaluation_datasets"

    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    example_count: Mapped[int] = mapped_column(Integer, nullable=False)
    expected_output_count: Mapped[int] = mapped_column(Integer, nullable=False)
    reference_answer_count: Mapped[int] = mapped_column(Integer, nullable=False)
    structured_count: Mapped[int] = mapped_column(Integer, nullable=False)


class EvaluationExample(UUIDPKMixin, Base):
    __tablename__ = "evaluation_examples"
    __table_args__ = (
        UniqueConstraint("dataset_id", "position", name="uq_evaluation_examples_dataset_position"),
    )

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"),
        nullable=False,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    expected_output: Mapped[str | None] = mapped_column(Text)
    reference_answer: Mapped[str | None] = mapped_column(Text)
    # `metadata` is reserved on declarative classes.
    example_metadata: Mapped[dict | None] = mapped_column("metadata", JSONB)


class EvaluationRun(UUIDPKMixin, TimestampMixin, Base):
    """One model + inference configuration evaluated on one dataset.
    `environment` records what actually served the run and which scorers were
    used; `summary` holds the aggregates."""

    __tablename__ = "evaluation_runs"

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    inference_engine_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inference_engines.id", ondelete="RESTRICT"), nullable=False
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("evaluation_datasets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    baseline_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evaluation_runs.id", ondelete="SET NULL")
    )
    judge_engine_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inference_engines.id", ondelete="SET NULL")
    )
    name: Mapped[str | None] = mapped_column(String(255))
    quantization: Mapped[str | None] = mapped_column(String(50))
    temperature: Mapped[float] = mapped_column(Float, nullable=False)
    top_p: Mapped[float] = mapped_column(Float, nullable=False)
    max_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    consistency_samples: Mapped[int] = mapped_column(Integer, nullable=False)
    semantic_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)

    status: Mapped[JobStatus] = mapped_column(
        Enum(
            JobStatus,
            name="job_status",
            values_callable=lambda enum_cls: [e.value for e in enum_cls],
        ),
        nullable=False,
        default=JobStatus.PENDING,
        index=True,
    )
    current_phase: Mapped[str | None] = mapped_column(String(20))
    total_examples: Mapped[int] = mapped_column(Integer, nullable=False)
    completed_examples: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text)
    # How often a worker started this run. A worker may only write to a run while
    # this still is the number it started with.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    environment: Mapped[dict | None] = mapped_column(JSONB)
    summary: Mapped[dict | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvaluationResponse(UUIDPKMixin, Base):
    """One saved response. `outcome` comes from deterministic checks only:
    passed, failed, unscored (no check applies) or error (nothing generated)."""

    __tablename__ = "evaluation_responses"
    __table_args__ = (
        UniqueConstraint("run_id", "example_id", name="uq_evaluation_responses_run_example"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False
    )
    example_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("evaluation_examples.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    response_text: Mapped[str | None] = mapped_column(Text)
    extra_samples: Mapped[list] = mapped_column(JSONB, nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    tokens_generated: Mapped[int | None] = mapped_column(Integer)
    finish_reason: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    failure_reasons: Mapped[list] = mapped_column(JSONB, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSONB, nullable=False)
    judge: Mapped[dict | None] = mapped_column(JSONB)
