import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin, UUIDPKMixin
from app.models.enums import EngineType, JobStatus, ModelSource, UserRole


class User(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str | None] = mapped_column(String(255))
    hashed_password: Mapped[str | None] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(
        Enum(
            UserRole, name="user_role", values_callable=lambda enum_cls: [e.value for e in enum_cls]
        ),
        nullable=False,
        default=UserRole.MEMBER,
    )
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)


class ModelEntry(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "models"
    __table_args__ = (UniqueConstraint("name", "provider", name="uq_models_name_provider"),)

    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    family: Mapped[str | None] = mapped_column(String(100))
    parameters_billion: Mapped[float | None] = mapped_column(Float)
    context_length: Mapped[int | None] = mapped_column(Integer)
    description: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )

    # Hugging Face registry metadata. `source` distinguishes a manually
    # entered model from one registered out of the Hugging Face catalog;
    # the hf_* / registry fields below stay null for manual entries.
    source: Mapped[ModelSource] = mapped_column(
        Enum(ModelSource, name="model_source", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
        default=ModelSource.MANUAL,
        index=True,
    )
    hf_model_id: Mapped[str | None] = mapped_column(String(255), unique=True, index=True)
    author: Mapped[str | None] = mapped_column(String(255))
    architecture: Mapped[str | None] = mapped_column(String(255))
    task: Mapped[str | None] = mapped_column(String(100))
    license: Mapped[str | None] = mapped_column(String(100))
    downloads: Mapped[int | None] = mapped_column(Integer)
    tags: Mapped[list | None] = mapped_column(JSONB)
    model_format: Mapped[str | None] = mapped_column(String(50))
    quantization_formats: Mapped[list | None] = mapped_column(JSONB)
    selected_quantization: Mapped[str | None] = mapped_column(String(50))
    model_url: Mapped[str | None] = mapped_column(String(500))
    estimated_memory_gb: Mapped[float | None] = mapped_column(Float)

    jobs: Mapped[list["BenchmarkJob"]] = relationship(back_populates="model")


class InferenceEngine(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "inference_engines"

    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    version: Mapped[str | None] = mapped_column(String(50))
    description: Mapped[str | None] = mapped_column(Text)

    # Engine configuration: which adapter to use and how to reach it.
    # model_path is for the local Transformers engine (a HF repo id or
    # local path); endpoint_url is for the remote vLLM/SGLang servers.
    engine_type: Mapped[EngineType] = mapped_column(
        Enum(EngineType, name="engine_type", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
        index=True,
    )
    model_path: Mapped[str | None] = mapped_column(String(500))
    endpoint_url: Mapped[str | None] = mapped_column(String(500))
    api_key: Mapped[str | None] = mapped_column(String(500))
    dtype: Mapped[str] = mapped_column(String(20), nullable=False, default="auto")
    device: Mapped[str] = mapped_column(String(20), nullable=False, default="auto")
    timeout_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    max_retries: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    # Set for an engine that does not serve a real model, e.g. a mock server.
    # Every run on it counts as demo data.
    is_demo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )

    jobs: Mapped[list["BenchmarkJob"]] = relationship(back_populates="inference_engine")


class GpuDevice(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "gpu_devices"
    __table_args__ = (
        UniqueConstraint("name", "device_index", name="uq_gpu_devices_name_device_index"),
    )

    name: Mapped[str] = mapped_column(String(255), nullable=False)
    vendor: Mapped[str] = mapped_column(String(50), nullable=False)
    memory_gb: Mapped[float | None] = mapped_column(Float)
    compute_capability: Mapped[str | None] = mapped_column(String(50))
    device_index: Mapped[int | None] = mapped_column(Integer)
    is_available: Mapped[bool] = mapped_column(default=True, nullable=False)

    jobs: Mapped[list["BenchmarkJob"]] = relationship(back_populates="gpu_device")
    samples: Mapped[list["GpuMonitoringSample"]] = relationship(
        back_populates="gpu_device", cascade="all, delete-orphan"
    )


class GpuMonitoringSample(UUIDPKMixin, Base):
    """One point-in-time resource reading, taken by the worker's monitoring
    service at a configurable interval. `gpu_device_id` is null on a
    CPU-only machine (no NVML/no NVIDIA GPU) -- the row still carries the
    CPU reading rather than being skipped. Every metric field is
    individually nullable because not every driver/card reports every
    metric (e.g. power draw); an unreported metric is left null here,
    never fabricated. `benchmark_job_id` is set only when a job was
    actually running at sample time, for best-effort per-job attribution."""

    __tablename__ = "gpu_monitoring_samples"
    __table_args__ = (
        Index("ix_gpu_monitoring_samples_device_recorded_at", "gpu_device_id", "recorded_at"),
    )

    gpu_device_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("gpu_devices.id", ondelete="CASCADE"), index=True
    )
    benchmark_job_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_jobs.id", ondelete="SET NULL"), index=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    gpu_utilization_percent: Mapped[float | None] = mapped_column(Float)
    gpu_memory_total_mb: Mapped[float | None] = mapped_column(Float)
    gpu_memory_used_mb: Mapped[float | None] = mapped_column(Float)
    gpu_memory_available_mb: Mapped[float | None] = mapped_column(Float)
    gpu_temperature_c: Mapped[float | None] = mapped_column(Float)
    power_watts: Mapped[float | None] = mapped_column(Float)
    cpu_percent: Mapped[float | None] = mapped_column(Float)
    cpu_memory_used_mb: Mapped[float | None] = mapped_column(Float)
    cpu_memory_total_mb: Mapped[float | None] = mapped_column(Float)

    gpu_device: Mapped["GpuDevice | None"] = relationship(back_populates="samples")
    benchmark_job: Mapped["BenchmarkJob | None"] = relationship(back_populates="gpu_samples")


class BenchmarkConfiguration(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "benchmark_configurations"

    name: Mapped[str] = mapped_column(String(255), nullable=False)
    quantization: Mapped[str | None] = mapped_column(String(50))
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    concurrency: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    extra_params: Mapped[dict | None] = mapped_column(JSONB)

    jobs: Mapped[list["BenchmarkJob"]] = relationship(back_populates="configuration")


class LoadTest(UUIDPKMixin, TimestampMixin, Base):
    """A concurrency sweep: runs the same workload across several
    concurrency levels (one child BenchmarkJob per level) so throughput,
    latency and error rate can be compared across them."""

    __tablename__ = "load_tests"

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    inference_engine_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inference_engines.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str | None] = mapped_column(String(255))
    concurrency_levels: Mapped[list] = mapped_column(JSONB, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    num_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    max_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=256)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    prompt_dataset: Mapped[str] = mapped_column(String(50), nullable=False, default="general")
    current_concurrency: Mapped[int | None] = mapped_column(Integer)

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
    error_message: Mapped[str | None] = mapped_column(Text)
    # How often a worker started this run. A worker may only write to a run while
    # this still is the number it started with.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    jobs: Mapped[list["BenchmarkJob"]] = relationship(
        back_populates="load_test", order_by="BenchmarkJob.created_at"
    )


class BenchmarkJob(UUIDPKMixin, TimestampMixin, Base):
    __tablename__ = "benchmark_jobs"
    __table_args__ = (Index("ix_benchmark_jobs_status_created_at", "status", "created_at"),)

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    inference_engine_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inference_engines.id", ondelete="RESTRICT"), nullable=False
    )
    configuration_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_configurations.id", ondelete="SET NULL")
    )
    gpu_device_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("gpu_devices.id", ondelete="SET NULL")
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL")
    )
    load_test_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("load_tests.id", ondelete="CASCADE"), index=True
    )
    quantization_comparison_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("quantization_comparisons.id", ondelete="CASCADE"),
        index=True,
    )

    hardware_configuration: Mapped[str | None] = mapped_column(String(255))
    quantization: Mapped[str | None] = mapped_column(String(50))
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    concurrency: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    num_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    max_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=256)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    prompt_dataset: Mapped[str] = mapped_column(String(50), nullable=False, default="general")
    completed_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Set for a run whose numbers are not real measurements.
    is_demo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )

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
    celery_task_id: Mapped[str | None] = mapped_column(String(255), index=True)
    error_message: Mapped[str | None] = mapped_column(Text)
    # How often a worker started this run. A worker may only write to a run while
    # this still is the number it started with.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    started_at: Mapped[datetime | None] = mapped_column()
    completed_at: Mapped[datetime | None] = mapped_column()

    model: Mapped["ModelEntry"] = relationship(back_populates="jobs")
    inference_engine: Mapped["InferenceEngine"] = relationship(back_populates="jobs")
    # Loaded with the job, which an async session cannot do later. Costs a query
    # only for jobs that have one.
    configuration: Mapped["BenchmarkConfiguration | None"] = relationship(
        back_populates="jobs", lazy="selectin"
    )
    gpu_device: Mapped["GpuDevice | None"] = relationship(back_populates="jobs")
    load_test: Mapped["LoadTest | None"] = relationship(back_populates="jobs")
    quantization_comparison: Mapped["QuantizationComparison | None"] = relationship(
        back_populates="jobs"
    )
    result: Mapped["BenchmarkResult | None"] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )
    metrics: Mapped[list["BenchmarkMetric"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    evaluation_results: Mapped[list["EvaluationResult"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    quantization_result: Mapped["QuantizationResult | None"] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )
    gpu_samples: Mapped[list["GpuMonitoringSample"]] = relationship(back_populates="benchmark_job")

    @property
    def speculative_decoding(self) -> dict | None:
        """Null for a standard run."""
        params = self.configuration.extra_params if self.configuration else None
        return (params or {}).get("speculative_decoding")


class BenchmarkResult(UUIDPKMixin, Base):
    __tablename__ = "benchmark_results"

    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_jobs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    total_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    successful_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens_generated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    throughput_tokens_per_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_avg_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_p50_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_p90_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_p95_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_p99_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_avg_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_p50_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_p90_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_p95_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ttft_p99_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    requests_per_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_tokens_per_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    input_token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    queue_wait_avg_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    queue_wait_p95_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    hardware_metadata: Mapped[dict | None] = mapped_column(JSONB)
    raw_ttft_samples: Mapped[list | None] = mapped_column(JSONB)
    raw_samples: Mapped[list | None] = mapped_column(JSONB)
    # One entry per measured request, in request order. The two lists above are
    # each sorted, so their values cannot be paired up.
    request_samples: Mapped[list | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)

    job: Mapped["BenchmarkJob"] = relationship(back_populates="result")


class BenchmarkMetric(UUIDPKMixin, Base):
    __tablename__ = "benchmark_metrics"
    __table_args__ = (Index("ix_benchmark_metrics_job_id_metric_name", "job_id", "metric_name"),)

    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_jobs.id", ondelete="CASCADE"), nullable=False
    )
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str | None] = mapped_column(String(50))
    recorded_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), nullable=False, index=True
    )

    job: Mapped["BenchmarkJob"] = relationship(back_populates="metrics")


class EvaluationResult(UUIDPKMixin, Base):
    __tablename__ = "evaluation_results"
    __table_args__ = (Index("ix_evaluation_results_job_id_metric_name", "job_id", "metric_name"),)

    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_jobs.id", ondelete="CASCADE"), nullable=False
    )
    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    details: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)

    job: Mapped["BenchmarkJob"] = relationship(back_populates="evaluation_results")


class QuantizationComparison(UUIDPKMixin, TimestampMixin, Base):
    """A quantization/precision sweep: runs the same workload under each
    configured quantization method (one child BenchmarkJob per method) so
    memory, load time, throughput, latency, disk size and quality can be
    compared across them against a chosen baseline."""

    __tablename__ = "quantization_comparisons"

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    inference_engine_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("inference_engines.id", ondelete="RESTRICT"), nullable=False
    )
    name: Mapped[str | None] = mapped_column(String(255))
    quantization_methods: Mapped[list] = mapped_column(JSONB, nullable=False)
    baseline_quantization: Mapped[str] = mapped_column(String(50), nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    num_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    max_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=256)
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    prompt_dataset: Mapped[str] = mapped_column(String(50), nullable=False, default="general")
    run_quality_eval: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    current_quantization: Mapped[str | None] = mapped_column(String(50))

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
    error_message: Mapped[str | None] = mapped_column(Text)
    # How often a worker started this run. A worker may only write to a run while
    # this still is the number it started with.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    jobs: Mapped[list["BenchmarkJob"]] = relationship(
        back_populates="quantization_comparison", order_by="BenchmarkJob.created_at"
    )


class QuantizationResult(UUIDPKMixin, Base):
    """Quantization-specific measurements for one BenchmarkJob, alongside
    its regular BenchmarkResult (throughput/latency/TTFT). Fields that
    cannot be genuinely measured for a given engine/hardware combination
    (e.g. load time for a remote vLLM/SGLang server) are left null, never
    guessed, and `supported` / `skip_reason` record why a configuration was
    skipped rather than silently omitted."""

    __tablename__ = "quantization_results"

    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_jobs.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    quantization_method: Mapped[str] = mapped_column(String(50), nullable=False)
    supported: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    skip_reason: Mapped[str | None] = mapped_column(Text)
    model_load_time_seconds: Mapped[float | None] = mapped_column(Float)
    gpu_memory_mb: Mapped[float | None] = mapped_column(Float)
    peak_gpu_memory_mb: Mapped[float | None] = mapped_column(Float)
    model_size_disk_gb: Mapped[float | None] = mapped_column(Float)
    quality_score: Mapped[float | None] = mapped_column(Float)
    quality_details: Mapped[dict | None] = mapped_column(JSONB)
    hardware_metadata: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    job: Mapped["BenchmarkJob"] = relationship(back_populates="quantization_result")


class BenchmarkReport(UUIDPKMixin, Base):
    __tablename__ = "benchmark_reports"

    job_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_jobs.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    summary: Mapped[str | None] = mapped_column(Text)
    format: Mapped[str] = mapped_column(String(20), nullable=False, default="json")
    content: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), nullable=False)
