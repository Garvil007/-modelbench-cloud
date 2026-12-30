import asyncio
import json
import platform
import uuid
from datetime import UTC, datetime

from sqlalchemy import text

from app.benchmark import aggregate_metrics, run_benchmark
from app.benchmark.metrics import RequestObservation
from app.celery_app import celery_app
from app.db import engine
from app.engines import EngineConfig, ResourceUsage
from app.engines.types import EngineNotAvailableError
from app.tasks.gpu_summary import load_gpu_summary
from app.tasks.inference import build_engine_config


def _now() -> datetime:
    return datetime.now(UTC)


def _load_job_row(job_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM benchmark_jobs WHERE id = :id"), {"id": job_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _load_engine_row(engine_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM inference_engines WHERE id = :id"), {"id": engine_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _current_status(job_id: str) -> str | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM benchmark_jobs WHERE id = :id"), {"id": job_id}
        ).scalar_one_or_none()


def set_job_status(job_id: str, status: str, **extra_cols: object) -> None:
    assignments = ", ".join([f"{col} = :{col}" for col in extra_cols])
    sep = ", " if assignments else ""
    with engine.begin() as conn:
        # Never overwrites a cancellation that landed while the job was working.
        conn.execute(
            text(
                f"UPDATE benchmark_jobs SET status = :status{sep}{assignments} "
                "WHERE id = :id AND status <> 'cancelled'"
            ),
            {"status": status, "id": job_id, **extra_cols},
        )


def set_job_progress(job_id: str, completed_requests: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE benchmark_jobs SET completed_requests = :n WHERE id = :id"),
            {"n": completed_requests, "id": job_id},
        )


def hardware_metadata(engine_config: EngineConfig, resource_usage: ResourceUsage) -> dict:
    """Records what actually ran this benchmark. Fields that can't be
    genuinely known/measured are omitted or left null rather than guessed."""
    import os

    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "engine_type": engine_config.engine_type.value,
        "device": engine_config.device,
        "dtype": engine_config.dtype,
        "resource_usage": {
            "cpu_percent": resource_usage.cpu_percent,
            "memory_mb": resource_usage.memory_mb,
            "gpu_memory_mb": resource_usage.gpu_memory_mb,
            "gpu_utilization_percent": resource_usage.gpu_utilization_percent,
            "gpu_name": resource_usage.gpu_name,
        },
    }


def request_samples(observations: list[RequestObservation]) -> list[dict]:
    """One entry per measured request, for export. Keeps only the type of an
    error: the message can quote a server response or an address."""
    return [
        {
            "request": number,
            "success": o.success,
            "ttft_ms": o.ttft_ms,
            "latency_ms": o.total_latency_ms,
            "queue_wait_ms": o.queue_wait_ms,
            "input_tokens": o.input_tokens,
            "output_tokens": o.output_tokens if o.success else None,
            "error_type": o.error.split(":", 1)[0] if o.error else None,
        }
        for number, o in enumerate(observations, start=1)
    ]


def token_count_source(observations: list[RequestObservation]) -> str:
    """Whether token counts came from the engine's tokenizer or an estimate."""
    measured = {o.has_measured_tokens for o in observations if o.success}
    if not measured:
        return "none"
    return "mixed" if len(measured) > 1 else "engine" if measured.pop() else "estimated"


def failure_message(observations: list[RequestObservation]) -> str | None:
    """A run without one successful request measured nothing, so it failed."""
    if not observations or any(o.success for o in observations):
        return None
    return f"All {len(observations)} requests failed. First error: {observations[0].error}"[:1000]


def save_benchmark_result(
    job_id: str,
    observations: list[RequestObservation],
    duration_seconds: float,
    engine_config: EngineConfig,
    resource_usage: ResourceUsage,
) -> None:
    """Aggregates real per-request observations and persists the result,
    then marks the owning benchmark job completed, or failed if no request
    succeeded. Shared by the single-job task and the load-test sweep, which
    calls this once per concurrency level. Never invents a result for a job
    that was cancelled mid-run."""
    metrics = aggregate_metrics(observations, duration_seconds)
    error = failure_message(observations)
    metadata = {
        **hardware_metadata(engine_config, resource_usage),
        "token_counts": token_count_source(observations),
        "gpu_summary": load_gpu_summary(job_id, engine_config, resource_usage, duration_seconds),
    }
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
                    queue_wait_avg_ms, queue_wait_p95_ms,
                    hardware_metadata, raw_samples, raw_ttft_samples, request_samples, created_at
                ) VALUES (
                    :id, :job_id, :total, :ok, :failed,
                    :error_rate, :output_tokens, :input_tokens, :duration,
                    :output_tps, :total_tps, :rps,
                    :lat_avg, :lat_p50, :lat_p90, :lat_p95, :lat_p99,
                    :ttft_avg, :ttft_p50, :ttft_p90, :ttft_p95, :ttft_p99,
                    :queue_avg, :queue_p95,
                    CAST(:hardware AS JSONB), CAST(:raw AS JSONB), CAST(:raw_ttft AS JSONB),
                    CAST(:requests AS JSONB), :now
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
                "queue_avg": metrics.queue_wait_avg_ms,
                "queue_p95": metrics.queue_wait_p95_ms,
                "hardware": json.dumps(metadata),
                "raw": json.dumps(latency_samples),
                "raw_ttft": json.dumps(ttft_samples),
                "requests": json.dumps(request_samples(observations)),
                "now": _now(),
            },
        )
        conn.execute(
            text(
                "UPDATE benchmark_jobs SET status = :status, error_message = :error, "
                "completed_at = :now WHERE id = :id AND status <> 'cancelled'"
            ),
            {
                "status": "failed" if error else "completed",
                "error": error,
                "now": _now(),
                "id": job_id,
            },
        )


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
        set_job_status(
            job_id, "failed", error_message="Inference engine not found", completed_at=_now()
        )
        return

    try:
        engine_config = build_engine_config(engine_row)
    except EngineNotAvailableError as exc:
        set_job_status(job_id, "failed", error_message=str(exc), completed_at=_now())
        return

    set_job_status(job_id, "initializing", started_at=_now())
    set_job_status(job_id, "running")

    def should_cancel() -> bool:
        return _current_status(job_id) == "cancelled"

    def on_progress(completed: int) -> None:
        set_job_progress(job_id, completed)

    try:
        observations, duration_seconds, resource_usage = asyncio.run(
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
        set_job_status(job_id, "failed", error_message=str(exc)[:1000], completed_at=_now())
        return

    if should_cancel():
        return

    save_benchmark_result(job_id, observations, duration_seconds, engine_config, resource_usage)
