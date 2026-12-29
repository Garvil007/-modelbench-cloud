import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from app.core.config import get_worker_settings
from app.db import engine
from app.services.resource_monitor import sample_cpu, sample_gpu


def _now() -> datetime:
    return datetime.now(UTC)


def _current_running_job_id() -> str | None:
    """Best-effort attribution: the most recently started benchmark job
    still marked running on this kind of worker, if any. A sample taken while nothing is running
    is still recorded (gpu_device activity doesn't pause between jobs),
    just with no job id attached."""
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT j.id FROM benchmark_jobs j "
                "JOIN inference_engines e ON e.id = j.inference_engine_id "
                "WHERE j.status = 'running' AND (e.device LIKE 'cuda%') = :uses_gpu "
                "ORDER BY j.started_at DESC LIMIT 1"
            ),
            {"uses_gpu": get_worker_settings().worker_queue == "gpu"},
        ).scalar_one_or_none()


def _upsert_gpu_device(name: str, device_index: int, memory_gb: float | None) -> str:
    with engine.begin() as conn:
        device_id = conn.execute(
            text(
                """
                INSERT INTO gpu_devices (id, created_at, updated_at, name, vendor, memory_gb,
                    device_index, is_available)
                VALUES (:id, :now, :now, :name, 'nvidia', :memory_gb, :device_index, true)
                ON CONFLICT ON CONSTRAINT uq_gpu_devices_name_device_index
                DO UPDATE SET memory_gb = EXCLUDED.memory_gb, is_available = true,
                    updated_at = :now
                RETURNING id
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "now": _now(),
                "name": name,
                "memory_gb": memory_gb,
                "device_index": device_index,
            },
        ).scalar_one()
    return str(device_id)


def _insert_sample(
    *,
    gpu_device_id: str | None,
    benchmark_job_id: str | None,
    gpu_utilization_percent: float | None,
    gpu_memory_total_mb: float | None,
    gpu_memory_used_mb: float | None,
    gpu_memory_available_mb: float | None,
    gpu_temperature_c: float | None,
    power_watts: float | None,
    cpu_percent: float | None,
    cpu_memory_used_mb: float | None,
    cpu_memory_total_mb: float | None,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO gpu_monitoring_samples (
                    id, gpu_device_id, benchmark_job_id, recorded_at,
                    gpu_utilization_percent, gpu_memory_total_mb, gpu_memory_used_mb,
                    gpu_memory_available_mb, gpu_temperature_c, power_watts,
                    cpu_percent, cpu_memory_used_mb, cpu_memory_total_mb
                ) VALUES (
                    :id, :gpu_device_id, :benchmark_job_id, :now,
                    :gpu_util, :gpu_mem_total, :gpu_mem_used,
                    :gpu_mem_avail, :gpu_temp, :power,
                    :cpu_percent, :cpu_mem_used, :cpu_mem_total
                )
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "gpu_device_id": gpu_device_id,
                "benchmark_job_id": benchmark_job_id,
                "now": _now(),
                "gpu_util": gpu_utilization_percent,
                "gpu_mem_total": gpu_memory_total_mb,
                "gpu_mem_used": gpu_memory_used_mb,
                "gpu_mem_avail": gpu_memory_available_mb,
                "gpu_temp": gpu_temperature_c,
                "power": power_watts,
                "cpu_percent": cpu_percent,
                "cpu_mem_used": cpu_memory_used_mb,
                "cpu_mem_total": cpu_memory_total_mb,
            },
        )


def _prune_old_samples(retention_hours: float) -> None:
    """Keeps the table bounded instead of growing forever at a fast
    sampling interval -- deletion is cheap thanks to the recorded_at
    index."""
    cutoff = _now() - timedelta(hours=retention_hours)
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM gpu_monitoring_samples WHERE recorded_at < :cutoff"),
            {"cutoff": cutoff},
        )


def sample_resources() -> None:
    """Takes one resource-usage reading and persists it. Called by the
    worker's reporter thread at a configurable interval -- never on every
    request or in a tight loop, so monitoring itself stays cheap. A machine
    with no NVIDIA GPU still gets a CPU-only row; a GPU machine gets one row
    per device, each carrying the same CPU reading. No metric is ever fabricated: an unsupported one is
    simply null, and the caller can tell "no GPU" from "GPU didn't report
    this one metric"."""
    settings = get_worker_settings()
    job_id = _current_running_job_id()
    cpu = sample_cpu()
    gpu_result = sample_gpu()

    if not gpu_result.samples:
        _insert_sample(
            gpu_device_id=None,
            benchmark_job_id=job_id,
            gpu_utilization_percent=None,
            gpu_memory_total_mb=None,
            gpu_memory_used_mb=None,
            gpu_memory_available_mb=None,
            gpu_temperature_c=None,
            power_watts=None,
            cpu_percent=cpu.cpu_percent,
            cpu_memory_used_mb=cpu.memory_used_mb,
            cpu_memory_total_mb=cpu.memory_total_mb,
        )
    else:
        for gpu in gpu_result.samples:
            memory_gb = gpu.memory_total_mb / 1024 if gpu.memory_total_mb is not None else None
            device_id = _upsert_gpu_device(gpu.name, gpu.index, memory_gb)
            _insert_sample(
                gpu_device_id=device_id,
                benchmark_job_id=job_id,
                gpu_utilization_percent=gpu.utilization_percent,
                gpu_memory_total_mb=gpu.memory_total_mb,
                gpu_memory_used_mb=gpu.memory_used_mb,
                gpu_memory_available_mb=gpu.memory_available_mb,
                gpu_temperature_c=gpu.temperature_c,
                power_watts=gpu.power_watts,
                cpu_percent=cpu.cpu_percent,
                cpu_memory_used_mb=cpu.memory_used_mb,
                cpu_memory_total_mb=cpu.memory_total_mb,
            )

    _prune_old_samples(settings.gpu_monitor_retention_hours)
