import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from app.models.enums import EngineType, ModelSource
from app.schemas.analytics import GpuMemorySource, QualityScore, RunSource

ReportFormat = Literal["pdf", "json", "csv"]
Verdict = Literal["better", "worse", "similar"]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]


class ReportCreate(BaseModel):
    job_id: uuid.UUID
    # Left out, a run from a quantization comparison uses that comparison's baseline.
    baseline_job_id: uuid.UUID | None = None
    title: Title | None = None


class ReportBenchmark(BaseModel):
    id: uuid.UUID
    source: RunSource
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class ReportModel(BaseModel):
    name: str
    provider: str
    family: str | None
    parameters_billion: float | None
    context_length: int | None
    architecture: str | None
    license: str | None
    source: ModelSource
    hf_model_id: str | None


class ReportEngine(BaseModel):
    """Leaves out the endpoint URL and API key: reports are made to be shared."""

    name: str
    engine_type: EngineType
    version: str | None
    model_path: str | None
    dtype: str
    device: str
    timeout_seconds: int
    max_retries: int


class ReportHardware(BaseModel):
    label: str
    gpu_name: str | None
    gpu_memory_gb: float | None
    # These describe the benchmark worker, which is not the model server for a
    # remote engine.
    worker_platform: str | None
    worker_cpu_count: int | None
    worker_python_version: str | None
    is_model_on_worker: bool


class ReportQuantization(BaseModel):
    method: str | None
    # False when the method is only a label entered for the run.
    applied_by_worker: bool
    model_load_time_seconds: float | None
    model_size_disk_gb: float | None


class ReportWorkload(BaseModel):
    prompt_dataset: str
    input_tokens: int
    output_tokens: int
    max_output_tokens: int
    num_requests: int
    concurrency: int
    batch_size: int
    temperature: float


class ComparisonRow(BaseModel):
    metric: str
    label: str
    unit: str
    baseline: float | None
    current: float | None
    change_percent: float | None
    verdict: Verdict | None


class ReportBaseline(BaseModel):
    benchmark_id: uuid.UUID
    label: str
    completed_at: datetime | None
    results: dict[str, float | None]
    rows: list[ComparisonRow]
    # Settings that differ between the two runs, e.g. "hardware: A here, B in the baseline".
    differences: list[str]


class ReportObservation(BaseModel):
    severity: Literal["critical", "warning", "info"]
    title: str
    detail: str
    recommendations: list[str] = []
    caveat: str | None = None


class RequestMeasurement(BaseModel):
    request: int
    success: bool
    ttft_ms: float | None
    latency_ms: float
    queue_wait_ms: float | None
    input_tokens: int
    # Null for a failed request: tokens received before the failure are not counted.
    output_tokens: int | None
    error_type: str | None


class ReportContent(BaseModel):
    """Everything in a report, frozen when the report is generated. A metric
    that was not measured is null, never zero."""

    schema_version: int = 1
    generated_at: datetime
    is_demo: bool
    benchmark: ReportBenchmark
    model: ReportModel
    engine: ReportEngine
    hardware: ReportHardware
    quantization: ReportQuantization
    workload: ReportWorkload
    results: dict[str, float | None]
    gpu_memory_source: GpuMemorySource | None
    quality: list[QualityScore]
    baseline: ReportBaseline | None
    baseline_note: str
    observations: list[ReportObservation]
    notes: list[str]
    # Null for runs from before requests were recorded one by one. Those only
    # have the two sample lists, which are sorted separately and cannot be paired.
    requests: list[RequestMeasurement] | None = None
    latency_samples_ms: list[float] | None = None
    ttft_samples_ms: list[float] | None = None


class ReportSummary(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    title: str
    summary: str
    created_at: datetime
    is_demo: bool
    model: str
    engine: str
    engine_type: EngineType
    quantization: str | None
    hardware: str
    benchmark_completed_at: datetime | None
    has_baseline: bool
    file_name: str


class ReportList(BaseModel):
    items: list[ReportSummary]
    total: int


class SectionRow(BaseModel):
    label: str
    value: str


class ReportSection(BaseModel):
    title: str
    rows: list[SectionRow]
    note: str | None = None


class ComparisonView(BaseModel):
    label: str
    baseline: str
    current: str
    change: str
    verdict: Verdict | None


class ReportDetail(ReportSummary):
    """A report ready for display. The PDF shows the same sections."""

    sections: list[ReportSection]
    baseline_label: str | None
    baseline_note: str
    baseline_differences: list[str]
    comparison: list[ComparisonView]
    observations: list[ReportObservation]
    notes: list[str]
