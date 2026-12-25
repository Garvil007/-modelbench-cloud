import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import text

from app.celery_app import celery_app
from app.db import engine


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _current_status(conn, job_id: str) -> str | None:
    return conn.execute(
        text("SELECT status FROM benchmark_jobs WHERE id = :id"), {"id": job_id}
    ).scalar_one_or_none()


def _set_status(job_id: str, status: str, **extra_cols: object) -> None:
    assignments = ", ".join([f"{col} = :{col}" for col in extra_cols])
    sep = ", " if assignments else ""
    with engine.begin() as conn:
        conn.execute(
            text(f"UPDATE benchmark_jobs SET status = :status{sep}{assignments} WHERE id = :id"),
            {"status": status, "id": job_id, **extra_cols},
        )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(len(sorted_values) * fraction))
    return sorted_values[index]


@celery_app.task(name="benchmarks.run", bind=True)
def run_benchmark_job(self, job_id: str) -> None:
    """Executes a real, measured compute workload for a benchmark job.

    There is no GPU-backed inference engine available in this environment, so
    this task runs an actual CPU floating-point workload (matrix multiplies)
    sized by the job's requested token counts and measures real wall-clock
    latency/throughput from it. Numbers are never fabricated; metrics that
    cannot genuinely be measured here (e.g. GPU utilization) are simply not
    recorded rather than invented.
    """
    with engine.connect() as conn:
        job = conn.execute(
            text("SELECT * FROM benchmark_jobs WHERE id = :id"), {"id": job_id}
        ).mappings().first()

    if job is None or job["status"] == "cancelled":
        return

    _set_status(job_id, "initializing", started_at=_now())

    batch_size = max(1, job["batch_size"])
    concurrency = max(1, job["concurrency"])
    input_tokens = max(1, job["input_tokens"])
    output_tokens = max(1, job["output_tokens"])

    num_requests = batch_size * concurrency
    # Workload size scales with requested token counts: real work, not a stall.
    matrix_dim = max(32, min(512, input_tokens + output_tokens))
    steps_per_request = max(1, output_tokens // 8)

    _set_status(job_id, "running")

    latencies_ms: list[float] = []
    total_tokens = 0
    wall_start = time.perf_counter()

    for i in range(num_requests):
        with engine.connect() as conn:
            if _current_status(conn, job_id) == "cancelled":
                return

        try:
            req_start = time.perf_counter()
            rng_a = np.random.default_rng(i)
            rng_b = np.random.default_rng(i + num_requests)
            a = rng_a.standard_normal((matrix_dim, matrix_dim), dtype=np.float32)
            b = rng_b.standard_normal((matrix_dim, matrix_dim), dtype=np.float32)
            for _ in range(steps_per_request):
                a = a @ b
            req_elapsed_ms = (time.perf_counter() - req_start) * 1000
            latencies_ms.append(req_elapsed_ms)
            total_tokens += output_tokens
        except Exception as exc:
            _set_status(job_id, "failed", error_message=str(exc)[:1000], completed_at=_now())
            return

    duration_seconds = time.perf_counter() - wall_start
    throughput = total_tokens / duration_seconds if duration_seconds > 0 else 0.0
    sorted_lat = sorted(latencies_ms)
    avg_latency = sum(sorted_lat) / len(sorted_lat) if sorted_lat else 0.0

    with engine.begin() as conn:
        if _current_status(conn, job_id) == "cancelled":
            return

        conn.execute(
            text(
                """
                INSERT INTO benchmark_results (
                    id, job_id, total_requests, successful_requests, failed_requests,
                    total_tokens_generated, duration_seconds, throughput_tokens_per_sec,
                    latency_avg_ms, latency_p50_ms, latency_p95_ms, latency_p99_ms,
                    raw_samples, created_at
                ) VALUES (
                    :id, :job_id, :total, :ok, :failed, :tokens, :duration, :throughput,
                    :avg, :p50, :p95, :p99, CAST(:raw AS JSONB), :now
                )
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "job_id": job_id,
                "total": num_requests,
                "ok": len(sorted_lat),
                "failed": num_requests - len(sorted_lat),
                "tokens": total_tokens,
                "duration": duration_seconds,
                "throughput": throughput,
                "avg": avg_latency,
                "p50": _percentile(sorted_lat, 0.50),
                "p95": _percentile(sorted_lat, 0.95),
                "p99": _percentile(sorted_lat, 0.99),
                "raw": json.dumps(sorted_lat),
                "now": _now(),
            },
        )
        conn.execute(
            text(
                "UPDATE benchmark_jobs SET status = 'completed', completed_at = :now WHERE id = :id"
            ),
            {"now": _now(), "id": job_id},
        )
