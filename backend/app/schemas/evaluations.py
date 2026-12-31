import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import JobStatus, QuantizationMethod

MAX_DATASET_CHARS = 5_000_000
MAX_CONSISTENCY_SAMPLES = 5
# Leaves headroom for the per-sample seed offset within a 32-bit integer.
MAX_SEED = 2**31 - 1 - MAX_CONSISTENCY_SAMPLES

Outcome = Literal["passed", "failed", "unscored", "error"]
ChangeFilter = Literal["all", "changed", "regressed", "fixed", "errored"]


class EvaluationDatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255, pattern=r"\S")
    description: str | None = Field(default=None, max_length=2000)
    jsonl: str = Field(max_length=MAX_DATASET_CHARS)


class EvaluationDatasetRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    content_sha256: str
    example_count: int
    expected_output_count: int
    reference_answer_count: int
    structured_count: int
    created_at: datetime


class EvaluationExampleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    position: int
    prompt: str
    expected_output: str | None
    reference_answer: str | None
    metadata: dict | None = Field(validation_alias="example_metadata")


class EvaluationRunCreate(BaseModel):
    """Defaults are the reproducible choice: greedy decoding, fixed seed."""

    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    dataset_id: uuid.UUID
    baseline_run_id: uuid.UUID | None = None
    judge_engine_id: uuid.UUID | None = None
    name: str | None = Field(default=None, max_length=255)
    quantization: QuantizationMethod | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_output_tokens: int = Field(default=256, gt=0, le=8192)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    consistency_samples: int = Field(default=1, ge=1, le=MAX_CONSISTENCY_SAMPLES)
    semantic_enabled: bool = True


class EvaluationRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    dataset_id: uuid.UUID
    baseline_run_id: uuid.UUID | None
    judge_engine_id: uuid.UUID | None
    name: str | None
    quantization: str | None
    temperature: float
    top_p: float
    max_output_tokens: int
    seed: int
    consistency_samples: int
    semantic_enabled: bool
    status: JobStatus
    current_phase: str | None
    total_examples: int
    completed_examples: int
    # Above 1 if another worker continued the run after its worker had stopped.
    attempt: int
    error_message: str | None
    environment: dict | None
    summary: dict | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class EvaluationResponseRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    position: int
    response_text: str | None
    extra_samples: list[str]
    latency_ms: float | None
    tokens_generated: int | None
    finish_reason: str | None
    error: str | None
    outcome: Outcome
    failure_reasons: list[str]
    metrics: dict
    judge: dict | None


class EvaluatedExample(BaseModel):
    example: EvaluationExampleRead
    response: EvaluationResponseRead


class ComparedExample(EvaluatedExample):
    baseline: EvaluationResponseRead


class Page[T](BaseModel):
    items: list[T]
    total: int


class MetricComparison(BaseModel):
    metric: str
    kind: Literal[
        "deterministic", "similarity_proxy", "unvalidated_judge", "behavior", "performance"
    ]
    pairs: int
    value: float | None
    baseline: float | None
    delta: float | None
    change: Literal[
        "higher", "lower", "no_clear_change", "insufficient_data", "no_data", "not_comparable"
    ]
    ci_low: float | None
    ci_high: float | None
    note: str | None


class EvaluationComparison(BaseModel):
    run: EvaluationRunRead
    baseline: EvaluationRunRead
    verdict: Literal[
        "regression",
        "more_errors",
        "fewer_failures",
        "no_clear_change",
        "no_deterministic_checks",
    ]
    p_value: float | None
    paired_examples: int
    checked_examples: int
    regressed: int
    fixed: int
    identical_responses: int
    errors: int
    baseline_errors: int
    warnings: list[str]
    metrics: list[MetricComparison]
