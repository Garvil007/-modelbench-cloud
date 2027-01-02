import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.enums import JobStatus, PromptDataset
from app.schemas.speculative import SpeculativeDecodingConfig, SpeculativeDecodingRead


class BenchmarkJobCreate(BaseModel):
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    configuration_id: uuid.UUID | None = None
    gpu_device_id: uuid.UUID | None = None
    hardware_configuration: str | None = Field(default=None, max_length=255)
    quantization: str | None = Field(default=None, max_length=50)
    batch_size: int = Field(default=1, gt=0, le=4096)
    concurrency: int = Field(default=1, gt=0, le=1024)
    input_tokens: int = Field(gt=0, le=1_000_000)
    output_tokens: int = Field(gt=0, le=1_000_000)
    num_requests: int = Field(default=10, gt=0, le=10_000)
    max_output_tokens: int | None = Field(default=None, gt=0, le=1_000_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    prompt_dataset: PromptDataset = "general"
    # Set for made-up or mock-server runs. Reports label them as demo data.
    is_demo: bool = False
    # Left out or disabled for a standard run.
    speculative_decoding: SpeculativeDecodingConfig | None = None

    @model_validator(mode="after")
    def _default_max_output_tokens(self) -> "BenchmarkJobCreate":
        if self.max_output_tokens is None:
            self.max_output_tokens = self.output_tokens
        return self


class BenchmarkJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    configuration_id: uuid.UUID | None
    # Set for a job that is one step of a load test or a quantization comparison.
    load_test_id: uuid.UUID | None
    quantization_comparison_id: uuid.UUID | None
    gpu_device_id: uuid.UUID | None
    hardware_configuration: str | None
    quantization: str | None
    batch_size: int
    concurrency: int
    input_tokens: int
    output_tokens: int
    num_requests: int
    max_output_tokens: int
    temperature: float
    prompt_dataset: str
    completed_requests: int
    is_demo: bool
    status: JobStatus
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    speculative_decoding: SpeculativeDecodingRead | None = None


class BenchmarkMetricRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    metric_name: str
    metric_value: float
    unit: str | None
    recorded_at: datetime


class BenchmarkResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    total_tokens_generated: int
    input_token_count: int
    duration_seconds: float
    throughput_tokens_per_sec: float
    total_tokens_per_sec: float
    requests_per_sec: float
    latency_avg_ms: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    ttft_avg_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    queue_wait_avg_ms: float
    queue_wait_p95_ms: float
    hardware_metadata: dict | None
    raw_samples: list[float] | None
    raw_ttft_samples: list[float] | None
    created_at: datetime


class EvaluationResultRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    metric_name: str
    score: float
    details: dict | None
    created_at: datetime


class BenchmarkJobDetail(BaseModel):
    job: BenchmarkJobRead
    result: BenchmarkResultRead | None
    metrics: list[BenchmarkMetricRead]
    evaluation_results: list[EvaluationResultRead]
