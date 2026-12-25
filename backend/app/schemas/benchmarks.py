import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import JobStatus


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


class BenchmarkJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    configuration_id: uuid.UUID | None
    gpu_device_id: uuid.UUID | None
    hardware_configuration: str | None
    quantization: str | None
    batch_size: int
    concurrency: int
    input_tokens: int
    output_tokens: int
    status: JobStatus
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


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
    total_tokens_generated: int
    duration_seconds: float
    throughput_tokens_per_sec: float
    latency_avg_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    raw_samples: list[float] | None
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
