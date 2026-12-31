import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.enums import JobStatus, PromptDataset, QuantizationMethod
from app.schemas.benchmarks import BenchmarkJobRead, BenchmarkResultRead

MAX_METHODS_PER_COMPARISON = len(QuantizationMethod)


class QuantizationComparisonCreate(BaseModel):
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    name: str | None = Field(default=None, max_length=255)
    quantization_methods: list[QuantizationMethod] = Field(
        min_length=1, max_length=MAX_METHODS_PER_COMPARISON
    )
    baseline_quantization: QuantizationMethod | None = None
    input_tokens: int = Field(gt=0, le=1_000_000)
    output_tokens: int = Field(gt=0, le=1_000_000)
    num_requests: int = Field(default=10, gt=0, le=10_000)
    max_output_tokens: int | None = Field(default=None, gt=0, le=1_000_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    prompt_dataset: PromptDataset = "general"
    run_quality_eval: bool = Field(default=True)

    @field_validator("quantization_methods")
    @classmethod
    def _dedupe_methods(cls, methods: list[QuantizationMethod]) -> list[QuantizationMethod]:
        deduped = list(dict.fromkeys(methods))
        if not deduped:
            raise ValueError("At least one quantization method is required")
        return deduped

    @model_validator(mode="after")
    def _defaults(self) -> "QuantizationComparisonCreate":
        if self.max_output_tokens is None:
            self.max_output_tokens = self.output_tokens
        if self.baseline_quantization is None:
            self.baseline_quantization = self.quantization_methods[0]
        elif self.baseline_quantization not in self.quantization_methods:
            raise ValueError("baseline_quantization must be one of quantization_methods")
        return self

    @property
    def resolved_max_output_tokens(self) -> int:
        return self.max_output_tokens or self.output_tokens


class QuantizationComparisonRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    name: str | None
    quantization_methods: list[str]
    baseline_quantization: str
    input_tokens: int
    output_tokens: int
    num_requests: int
    max_output_tokens: int
    temperature: float
    prompt_dataset: str
    run_quality_eval: bool
    current_quantization: str | None
    status: JobStatus
    # Above 1 if another worker continued the run after its worker had stopped.
    attempt: int
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class QuantizationResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    quantization_method: str
    supported: bool
    skip_reason: str | None
    model_load_time_seconds: float | None
    gpu_memory_mb: float | None
    peak_gpu_memory_mb: float | None
    model_size_disk_gb: float | None
    quality_score: float | None
    quality_details: dict | None
    hardware_metadata: dict | None
    created_at: datetime


class QuantizationMethodResult(BaseModel):
    quantization: str
    job: BenchmarkJobRead
    benchmark_result: BenchmarkResultRead | None
    quantization_result: QuantizationResultRead | None


class QuantizationComparisonRow(BaseModel):
    """One row of the comparison table: a method's raw metrics plus its
    percentage difference against the comparison's baseline method. A
    `None` percentage means the metric wasn't measurable for this method,
    the baseline, or both -- never a fabricated 0%."""

    quantization: str
    supported: bool
    skip_reason: str | None
    model_load_time_seconds: float | None
    gpu_memory_mb: float | None
    peak_gpu_memory_mb: float | None
    model_size_disk_gb: float | None
    quality_score: float | None
    throughput_tokens_per_sec: float | None
    latency_p95_ms: float | None
    ttft_avg_ms: float | None
    is_baseline: bool
    pct_vs_baseline: dict[str, float | None]


class QuantizationComparisonDetail(BaseModel):
    comparison: QuantizationComparisonRead
    methods: list[QuantizationMethodResult]
    comparison_table: list[QuantizationComparisonRow]


class SupportedQuantizationRead(BaseModel):
    engine_type: str
    supported_methods: list[str]
    notes: str
