import asyncio
import json
import logging
import uuid

from sqlalchemy import text

from app.benchmark import run_quantization_benchmark
from app.benchmark.quantization_runner import QuantizationRunResult
from app.celery_app import celery_app
from app.db import engine, retry_database
from app.engines import EngineConfig
from app.engines.types import LoadMetrics, ResourceUsage
from app.services.run_claims import RunClaim, claim_run
from app.tasks.benchmarks import (
    _load_engine_row,
    _now,
    describe_error,
    hardware_metadata,
    save_benchmark_result,
    set_job_status,
)
from app.tasks.inference import build_engine_config

logger = logging.getLogger(__name__)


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


def _take_over_methods(comparison_id: str) -> set[str]:
    """The methods that an earlier worker finished, which is when their
    quantization result was saved. Removes the one it was working on."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "DELETE FROM benchmark_jobs j WHERE j.quantization_comparison_id = :id AND NOT "
                "EXISTS (SELECT 1 FROM quantization_results r WHERE r.job_id = j.id)"
            ),
            {"id": comparison_id},
        )
        return set(
            conn.execute(
                text(
                    "SELECT quantization FROM benchmark_jobs WHERE quantization_comparison_id = :id"
                ),
                {"id": comparison_id},
            ).scalars()
        )


def _create_child_job(claim: RunClaim, comparison: dict, quantization: str) -> str | None:
    """Creates one benchmark_jobs row for a single quantization method of
    a comparison sweep, bypassing the ORM (this worker only has a sync
    engine) but filling every NOT NULL column the schema requires. Returns
    None if the comparison no longer belongs to this worker."""
    job_id = str(uuid.uuid4())
    now = _now()
    with engine.begin() as conn:
        if not claim.lock(conn):
            return None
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
    metadata = hardware_metadata(engine_config, run_result.resource_usage, run_result.model)

    def write() -> None:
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
                    ON CONFLICT (job_id) DO NOTHING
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

    retry_database(write)


def _run_method(claim: RunClaim, comparison: dict, engine_row: dict, quantization: str) -> bool:
    """Measures one method. Returns whether the comparison can go on."""
    engine_config = build_engine_config(engine_row, quantization=quantization)
    job_id = _create_child_job(claim, comparison, quantization)
    if job_id is None:
        return False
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
                should_cancel=lambda: not claim.is_active(),
            )
        )
    except Exception as exc:
        logger.exception("Method %s of comparison %s failed", quantization, claim.run_id)
        run_result = QuantizationRunResult(
            supported=False,
            skip_reason=describe_error(exc),
            load_metrics=LoadMetrics(),
            resource_usage=ResourceUsage(),
        )

    if not claim.is_active():
        set_job_status(job_id, "cancelled", completed_at=_now())
        return False
    if run_result.supported:
        save_benchmark_result(
            job_id,
            run_result.observations,
            run_result.duration_seconds,
            engine_config,
            run_result.resource_usage,
            run_result.model,
        )
    else:
        reason = (run_result.skip_reason or "Unsupported configuration")[:1000]
        set_job_status(job_id, "failed", error_message=reason, completed_at=_now())
    # Last, because it is what marks the method as finished.
    _save_quantization_result(job_id, quantization, run_result, engine_config)
    return True


@celery_app.task(name="quantization.run", bind=True)
def run_quantization_comparison(self, comparison_id: str) -> None:
    """Runs the same workload under each configured quantization method in
    turn, so memory, load time, throughput, latency, disk size and
    quality can be compared across them. Each method is a real,
    independently measured run -- an unsupported combination (missing
    bitsandbytes, no CUDA device, an engine that can't apply the method)
    is recorded as such and skipped, never faked, and never aborts the
    rest of the comparison. If the worker dies, another one continues after
    the last finished method."""
    claim = claim_run("quantization_comparisons", comparison_id)
    if claim is None:
        return
    comparison = _load_comparison_row(comparison_id)
    engine_row = _load_engine_row(str(comparison["inference_engine_id"])) if comparison else None
    try:
        if comparison is None or engine_row is None:
            raise LookupError("Inference engine not found")
        build_engine_config(engine_row)
        finished = _take_over_methods(comparison_id)
    except Exception as exc:
        logger.exception("Comparison %s could not start", comparison_id)
        claim.update(status="failed", error_message=describe_error(exc), completed_at=_now())
        return

    for quantization in comparison["quantization_methods"]:
        if quantization in finished:
            continue
        if not claim.update(current_quantization=quantization):
            return
        if not _run_method(claim, comparison, engine_row, quantization):
            return
    claim.update(status="completed", current_quantization=None, completed_at=_now())
