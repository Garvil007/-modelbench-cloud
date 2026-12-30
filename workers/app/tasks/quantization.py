import asyncio
import json
import uuid

from sqlalchemy import text

from app.benchmark import run_quantization_benchmark
from app.benchmark.quantization_runner import QuantizationRunResult
from app.celery_app import celery_app
from app.db import engine
from app.engines import EngineConfig
from app.engines.types import EngineNotAvailableError, LoadMetrics, ResourceUsage
from app.tasks.benchmarks import _now, hardware_metadata, save_benchmark_result, set_job_status
from app.tasks.inference import build_engine_config


def _load_comparison_row(comparison_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(
                text("SELECT * FROM quantization_comparisons WHERE id = :id"),
                {"id": comparison_id},
            )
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


def _current_comparison_status(comparison_id: str) -> str | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM quantization_comparisons WHERE id = :id"),
            {"id": comparison_id},
        ).scalar_one_or_none()


def _set_comparison(comparison_id: str, status: str, **extra_cols: object) -> None:
    assignments = ", ".join([f"{col} = :{col}" for col in extra_cols])
    sep = ", " if assignments else ""
    with engine.begin() as conn:
        conn.execute(
            text(
                f"UPDATE quantization_comparisons SET status = :status{sep}{assignments} "
                "WHERE id = :id AND (status <> 'cancelled' OR :is_cancelling)"
            ),
            {
                "status": status,
                "id": comparison_id,
                "is_cancelling": status == "cancelled",
                **extra_cols,
            },
        )


def _create_child_job(comparison: dict, quantization: str) -> str:
    """Creates one benchmark_jobs row for a single quantization method of
    a comparison sweep, bypassing the ORM (this worker only has a sync
    engine) but filling every NOT NULL column the schema requires."""
    job_id = str(uuid.uuid4())
    now = _now()
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO benchmark_jobs (
                    id, created_at, updated_at, model_id, inference_engine_id,
                    quantization_comparison_id, quantization,
                    batch_size, concurrency, input_tokens, output_tokens, num_requests,
                    max_output_tokens, temperature, prompt_dataset, completed_requests,
                    status, started_at
                ) VALUES (
                    :id, :now, :now, :model_id, :engine_id,
                    :comparison_id, :quantization,
                    1, 1, :input_tokens, :output_tokens, :num_requests,
                    :max_output_tokens, :temperature, :prompt_dataset, 0,
                    'running', :now
                )
                """
            ),
            {
                "id": job_id,
                "now": now,
                "model_id": comparison["model_id"],
                "engine_id": comparison["inference_engine_id"],
                "comparison_id": comparison["id"],
                "quantization": quantization,
                "input_tokens": comparison["input_tokens"],
                "output_tokens": comparison["output_tokens"],
                "num_requests": comparison["num_requests"],
                "max_output_tokens": comparison["max_output_tokens"],
                "temperature": comparison["temperature"],
                "prompt_dataset": comparison["prompt_dataset"],
            },
        )
    return job_id


def _save_quantization_result(
    job_id: str,
    quantization: str,
    run_result: QuantizationRunResult,
    engine_config: EngineConfig,
) -> None:
    """Persists the quantization-specific measurements for one job,
    alongside whatever benchmark_results row save_benchmark_result wrote
    (or didn't, if the configuration was unsupported)."""
    load = run_result.load_metrics
    quality = run_result.quality
    quality_details = {"per_prompt": quality.per_prompt} if quality else None
    metadata = hardware_metadata(engine_config, run_result.resource_usage)

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO quantization_results (
                    id, job_id, quantization_method, supported, skip_reason,
                    model_load_time_seconds, gpu_memory_mb, peak_gpu_memory_mb,
                    model_size_disk_gb, quality_score, quality_details,
                    hardware_metadata, created_at
                ) VALUES (
                    :id, :job_id, :quantization, :supported, :skip_reason,
                    :load_time, :gpu_mem, :peak_gpu_mem,
                    :disk_gb, :quality_score, CAST(:quality_details AS JSONB),
                    CAST(:hardware AS JSONB), :now
                )
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "job_id": job_id,
                "quantization": quantization,
                "supported": run_result.supported,
                "skip_reason": run_result.skip_reason,
                "load_time": load.load_time_seconds,
                "gpu_mem": load.gpu_memory_mb,
                "peak_gpu_mem": load.peak_gpu_memory_mb,
                "disk_gb": load.model_size_disk_gb,
                "quality_score": quality.score if quality else None,
                "quality_details": json.dumps(quality_details) if quality_details else None,
                "hardware": json.dumps(metadata),
                "now": _now(),
            },
        )


@celery_app.task(name="quantization.run", bind=True)
def run_quantization_comparison(self, comparison_id: str) -> None:
    """Runs the same workload under each configured quantization method in
    turn, so memory, load time, throughput, latency, disk size and
    quality can be compared across them. Each method is a real,
    independently measured run -- an unsupported combination (missing
    bitsandbytes, no CUDA device, an engine that can't apply the method)
    is recorded as such and skipped, never faked, and never aborts the
    rest of the comparison."""
    comparison = _load_comparison_row(comparison_id)
    if comparison is None or comparison["status"] == "cancelled":
        return

    engine_row = _load_engine_row(str(comparison["inference_engine_id"]))
    if engine_row is None:
        _set_comparison(
            comparison_id, "failed", error_message="Inference engine not found", completed_at=_now()
        )
        return

    try:
        build_engine_config(engine_row)
    except EngineNotAvailableError as exc:
        _set_comparison(comparison_id, "failed", error_message=str(exc), completed_at=_now())
        return

    _set_comparison(comparison_id, "running", started_at=_now())

    def should_cancel() -> bool:
        return _current_comparison_status(comparison_id) == "cancelled"

    for quantization in comparison["quantization_methods"]:
        if should_cancel():
            _set_comparison(comparison_id, "cancelled", completed_at=_now())
            return

        _set_comparison(comparison_id, "running", current_quantization=quantization)
        job_id = _create_child_job(comparison, quantization)
        engine_config = build_engine_config(engine_row, quantization=quantization)

        try:
            run_result = asyncio.run(
                run_quantization_benchmark(
                    engine_config,
                    prompt_dataset=comparison["prompt_dataset"],
                    input_tokens=comparison["input_tokens"],
                    max_output_tokens=comparison["max_output_tokens"],
                    temperature=comparison["temperature"],
                    num_requests=comparison["num_requests"],
                    run_quality_eval=comparison["run_quality_eval"],
                    should_cancel=should_cancel,
                )
            )
        except Exception as exc:
            message = str(exc)[:1000]
            set_job_status(job_id, "failed", error_message=message, completed_at=_now())
            _save_quantization_result(
                job_id,
                quantization,
                QuantizationRunResult(
                    supported=False,
                    skip_reason=message,
                    load_metrics=LoadMetrics(),
                    resource_usage=ResourceUsage(),
                ),
                engine_config,
            )
            continue

        if should_cancel():
            set_job_status(job_id, "cancelled", completed_at=_now())
            _set_comparison(comparison_id, "cancelled", completed_at=_now())
            return

        if not run_result.supported:
            set_job_status(
                job_id,
                "failed",
                error_message=(run_result.skip_reason or "Unsupported configuration")[:1000],
                completed_at=_now(),
            )
            _save_quantization_result(job_id, quantization, run_result, engine_config)
            continue

        save_benchmark_result(
            job_id,
            run_result.observations,
            run_result.duration_seconds,
            engine_config,
            run_result.resource_usage,
        )
        _save_quantization_result(job_id, quantization, run_result, engine_config)

    _set_comparison(comparison_id, "completed", current_quantization=None, completed_at=_now())
