import asyncio
import json
import platform
import uuid
from datetime import UTC, datetime

from sqlalchemy import text

from app.benchmark import aggregate_metrics, run_benchmark
from app.celery_app import celery_app
from app.db import engine
from app.tasks.inference import build_engine_config


def _now() -> datetime:
    return datetime.now(UTC)


def _load_job_row(job_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM benchmark_jobs WHERE id = :id"), {"id": job_id}
        ).mappings().first()
    return dict(row) if row else None


def _load_engine_row(engine_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM inference_engines WHERE id = :id"), {"id": engine_id}
        ).mappings().first()
    return dict(row) if row else None


def _current_status(job_id: str) -> str | None:
    with engine.connect() as conn:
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


def _set_progress(job_id: str, completed_requests: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE benchmark_jobs SET completed_requests = :n WHERE id = :id"),
            {"n": completed_requests, "id": job_id},
        )


def _hardware_metadata(engine_config) -> dict:
    """Records what actually ran this benchmark. Fields that can't be
    genuinely known here are omitted rather than guessed."""
    import os

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "engine_type": engine_config.engine_type.value,
        "device": engine_config.device,
        "dtype": engine_config.dtype,
    }


@celery_app.task(name="benchmarks.run", bind=True)
def run_benchmark_job(self, job_id: str) -> None:
    """Runs the real LLM-inference benchmark workflow: initializes the
    configured engine once, runs warm-up requests (discarded), then the
    measured workload at the configured concurrency, capturing per-request
    TTFT and latency via actual streaming events. Metrics are aggregated
    from those real observations only — nothing here is fabricated.
    """
    job = _load_job_row(job_id)
    if job is None or job["status"] == "cancelled":
        return

    engine_row = _load_engine_row(str(job["inference_engine_id"]))
    if engine_row is None:
        _set_status(
            job_id, "failed", error_message="Inference engine not found", completed_at=_now()
        )
        return

    engine_config = build_engine_config(engine_row)

    _set_status(job_id, "initializing", started_at=_now())
    _set_status(job_id, "running")

    def should_cancel() -> bool:
        return _current_status(job_id) == "cancelled"

    def on_progress(completed: int) -> None:
        _set_progress(job_id, completed)

    try:
        observations, duration_seconds = asyncio.run(
            run_benchmark(
                engine_config,
                prompt_dataset=job["prompt_dataset"],
                input_tokens=job["input_tokens"],
                max_output_tokens=job["max_output_tokens"],
                temperature=job["temperature"],
                num_requests=job["num_requests"],
                concurrency=job["concurrency"],
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        )
    except Exception as exc:
        _set_status(job_id, "failed", error_message=str(exc)[:1000], completed_at=_now())
        return

    if should_cancel():
        return

    metrics = aggregate_metrics(observations, duration_seconds)
    hardware_metadata = _hardware_metadata(engine_config)
    latency_samples = sorted(o.total_latency_ms for o in observations if o.success)
    ttft_samples = sorted(o.ttft_ms for o in observations if o.success and o.ttft_ms is not None)

    with engine.begin() as conn:
        if _current_status(job_id) == "cancelled":
            return

        conn.execute(
            text(
                """
                INSERT INTO benchmark_results (
                    id, job_id, total_requests, successful_requests, failed_requests,
                    error_rate, total_tokens_generated, input_token_count, duration_seconds,
                    throughput_tokens_per_sec, total_tokens_per_sec, requests_per_sec,
                    latency_avg_ms, latency_p50_ms, latency_p90_ms, latency_p95_ms, latency_p99_ms,
                    ttft_avg_ms, ttft_p50_ms, ttft_p90_ms, ttft_p95_ms, ttft_p99_ms,
                    hardware_metadata, raw_samples, raw_ttft_samples, created_at
                ) VALUES (
                    :id, :job_id, :total, :ok, :failed,
                    :error_rate, :output_tokens, :input_tokens, :duration,
                    :output_tps, :total_tps, :rps,
                    :lat_avg, :lat_p50, :lat_p90, :lat_p95, :lat_p99,
                    :ttft_avg, :ttft_p50, :ttft_p90, :ttft_p95, :ttft_p99,
                    CAST(:hardware AS JSONB), CAST(:raw AS JSONB), CAST(:raw_ttft AS JSONB), :now
                )
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "job_id": job_id,
                "total": metrics.total_requests,
                "ok": metrics.successful_requests,
                "failed": metrics.failed_requests,
                "error_rate": metrics.error_rate,
                "output_tokens": metrics.output_token_count,
                "input_tokens": metrics.input_token_count,
                "duration": metrics.duration_seconds,
                "output_tps": metrics.output_tokens_per_sec,
                "total_tps": metrics.total_tokens_per_sec,
                "rps": metrics.requests_per_sec,
                "lat_avg": metrics.latency_avg_ms,
                "lat_p50": metrics.latency_p50_ms,
                "lat_p90": metrics.latency_p90_ms,
                "lat_p95": metrics.latency_p95_ms,
                "lat_p99": metrics.latency_p99_ms,
                "ttft_avg": metrics.ttft_avg_ms,
                "ttft_p50": metrics.ttft_p50_ms,
                "ttft_p90": metrics.ttft_p90_ms,
                "ttft_p95": metrics.ttft_p95_ms,
                "ttft_p99": metrics.ttft_p99_ms,
                "hardware": json.dumps(hardware_metadata),
                "raw": json.dumps(latency_samples),
                "raw_ttft": json.dumps(ttft_samples),
                "now": _now(),
            },
        )
        conn.execute(
            text(
                "UPDATE benchmark_jobs SET status = 'completed', completed_at = :now WHERE id = :id"
            ),
            {"now": _now(), "id": job_id},
        )
