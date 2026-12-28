import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class GpuDeviceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    vendor: str
    memory_gb: float | None
    compute_capability: str | None
    device_index: int | None
    is_available: bool
    created_at: datetime


class GpuMonitoringSampleRead(BaseModel):
    """One point-in-time reading. Every metric is independently nullable
    -- a null means this driver/card/machine couldn't report it, never a
    fabricated value."""

    model_config = ConfigDict(from_attributes=True)

    recorded_at: datetime
    gpu_utilization_percent: float | None
    gpu_memory_total_mb: float | None
    gpu_memory_used_mb: float | None
    gpu_memory_available_mb: float | None
    gpu_temperature_c: float | None
    power_watts: float | None
    cpu_percent: float | None
    cpu_memory_used_mb: float | None
    cpu_memory_total_mb: float | None


class GpuPeakMetrics(BaseModel):
    """Historical maxima, kept separate from the current reading so the
    two are never confused in the UI."""

    peak_gpu_utilization_percent: float | None
    peak_gpu_memory_used_mb: float | None
    peak_gpu_temperature_c: float | None
    peak_power_watts: float | None
    since: datetime | None


class GpuDeviceSnapshot(BaseModel):
    device: GpuDeviceRead
    current: GpuMonitoringSampleRead | None
    peak: GpuPeakMetrics


class CpuSnapshot(BaseModel):
    recorded_at: datetime | None
    cpu_percent: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None


class GpuMonitorStatus(BaseModel):
    """Whether this deployment currently has any NVIDIA GPU reporting via
    NVML. Never assumed true -- only set once the worker has actually
    reported at least one sample."""

    gpu_available: bool
    device_count: int
    reason: str | None
    last_sample_at: datetime | None


class JobResourceUsage(BaseModel):
    benchmark_job_id: uuid.UUID
    samples: list[GpuMonitoringSampleRead]
    peak: GpuPeakMetrics
