import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.models.enums import EngineType

MAX_ANALYTICS_RUNS = 1000

STANDARD_DECODING = "Standard"
GroupBy = Literal["model", "engine", "quantization", "hardware", "workload"]
RunSource = Literal["benchmark", "load_test", "quantization"]
# How a GPU memory number was obtained. The three are not interchangeable.
GpuMemorySource = Literal["device_samples", "process_peak", "process_allocated"]


class QualityScore(BaseModel):
    """A 0-1 quality score attached to a run. Scores are only comparable
    within one `source_key`, because each source uses its own prompts."""

    source_key: str
    source_label: str
    score: float
    examples: int


class AnalyticsRun(BaseModel):
    """One completed benchmark run, normalized for comparison. A metric that
    was not measured is null, never zero."""

    id: uuid.UUID
    created_at: datetime
    source: RunSource
    is_demo: bool = False

    model_id: uuid.UUID
    model: str
    engine_id: uuid.UUID
    engine: str
    engine_type: EngineType
    quantization: str | None
    hardware: str
    workload: str
    input_tokens: int
    max_output_tokens: int
    concurrency: int
    # Names the speculative decoding of the run, if it used any.
    decoding: str = STANDARD_DECODING

    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float | None
    throughput_tokens_per_sec: float | None
    requests_per_sec: float | None
    latency_avg_ms: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    ttft_avg_ms: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    time_per_output_token_ms: float | None
    queue_wait_avg_ms: float | None
    queue_wait_p95_ms: float | None

    gpu_memory_mb: float | None
    gpu_memory_source: GpuMemorySource | None
    gpu_memory_percent: float | None
    gpu_utilization_percent: float | None
    process_memory_mb: float | None

    quality: list[QualityScore]


class AnalyticsRunList(BaseModel):
    runs: list[AnalyticsRun]
    # Matching runs in the database; more than len(runs) when the limit cut some off.
    total: int


class ComparisonRequest(BaseModel):
    run_ids: list[uuid.UUID] = Field(min_length=1, max_length=MAX_ANALYTICS_RUNS)
    group_by: GroupBy = "model"


class MetricStat(BaseModel):
    median: float
    min: float
    max: float
    runs: int


class ComparisonGroup(BaseModel):
    key: str
    run_count: int
    metrics: dict[str, MetricStat | None]


class InsightEvidence(BaseModel):
    label: str
    value: str
    # The rule's limit for this value, when the value is what triggered the rule.
    threshold: str | None = None


class Insight(BaseModel):
    rule: str
    severity: Literal["critical", "warning", "info"]
    title: str
    subject: str
    explanation: str
    evidence: list[InsightEvidence]
    recommendations: list[str]
    caveat: str | None
    run_ids: list[uuid.UUID]


class InsightCheck(BaseModel):
    """Whether a rule could be evaluated at all, so that "no finding" is never
    confused with "no data"."""

    rule: str
    label: str
    status: Literal["triggered", "clear", "not_measured"]
    detail: str


class ComparisonResult(BaseModel):
    group_by: GroupBy
    groups: list[ComparisonGroup]
    warnings: list[str]
    insights: list[Insight]
    checks: list[InsightCheck]
