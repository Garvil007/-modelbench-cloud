"""Condenses a run's GPU monitoring samples into a few numbers stored with its
result. The samples themselves are deleted after the retention period, so
anything the analytics page needs later has to be saved when the run ends."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import timedelta
from statistics import fmean
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import text

from app.db import engine
from app.engines import EngineConfig, ResourceUsage
from app.engines.types import EngineType

SAME_MACHINE_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def uses_worker_gpu(config: EngineConfig, usage: ResourceUsage) -> bool:
    """Whether this machine's GPU readings can describe the run. A server on
    another host cannot be observed from here, and a local model that has no
    GPU memory ran on the CPU."""
    if config.engine_type == EngineType.TRANSFORMERS:
        return usage.gpu_memory_mb is not None
    return urlsplit(config.endpoint_url or "").hostname in SAME_MACHINE_HOSTS


def summarize_samples(rows: Sequence[Mapping[str, Any]]) -> dict | None:
    """Peak memory and average utilization of the device that held the most
    memory. Averaging in idle devices would hide a busy one."""
    by_device: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["used_mb"] is not None:
            by_device[row["device_id"]].append(row)
    if not by_device:
        return None
    samples = max(by_device.values(), key=lambda device: max(row["used_mb"] for row in device))
    peak = max(row["used_mb"] for row in samples)
    total = samples[0]["total_mb"]
    utilization = [row["utilization"] for row in samples if row["utilization"] is not None]
    return {
        "device_name": samples[0]["device_name"],
        "peak_memory_mb": peak,
        "peak_memory_percent": peak / total * 100 if total else None,
        "avg_utilization_percent": fmean(utilization) if utilization else None,
        "samples": len(samples),
    }


def load_gpu_summary(
    job_id: str, config: EngineConfig, usage: ResourceUsage, duration_seconds: float
) -> dict | None:
    """Covers only the measured requests: model loading, warm-up and quality
    checks have a different GPU profile."""
    if not uses_worker_gpu(config, usage):
        return None
    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT s.gpu_device_id AS device_id, d.name AS device_name,
                        s.gpu_memory_used_mb AS used_mb, s.gpu_memory_total_mb AS total_mb,
                        s.gpu_utilization_percent AS utilization
                    FROM gpu_monitoring_samples s
                    JOIN gpu_devices d ON d.id = s.gpu_device_id
                    WHERE s.benchmark_job_id = :job_id
                        AND s.recorded_at BETWEEN :start AND :end
                    """
                ),
                {
                    "job_id": job_id,
                    "start": usage.recorded_at - timedelta(seconds=duration_seconds),
                    "end": usage.recorded_at,
                },
            )
            .mappings()
            .all()
        )
    return summarize_samples(rows)
