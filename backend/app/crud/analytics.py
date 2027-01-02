"""Loads completed benchmark runs and normalizes them for analytics."""

import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import contains_eager, defer, joinedload

from app.core.exceptions import NotFoundError
from app.models.enums import LOCALLY_MEASURABLE_LOAD_METRICS, JobStatus
from app.models.evaluation_tables import EvaluationDataset, EvaluationRun
from app.models.tables import (
    BenchmarkJob,
    BenchmarkResult,
    GpuDevice,
    InferenceEngine,
    ModelEntry,
    QuantizationResult,
)
from app.schemas.analytics import (
    STANDARD_DECODING,
    AnalyticsRun,
    GpuMemorySource,
    QualityScore,
    RunSource,
)
from app.schemas.speculative import CONFIGURATION_KEY

HARDWARE_NOT_RECORDED = "Not recorded"
QUICK_CHECK_KEY = "quick_check"
QUICK_CHECK_LABEL = "Quantization quick check"
# The worker stores this in place of an answer it could not generate.
# Written by older workers. Newer ones store null for a failed generation.
FAILED_ANSWER_PREFIX = "<error:"

ConfigKey = tuple[uuid.UUID, uuid.UUID, str | None]


@dataclass(frozen=True)
class GpuReading:
    memory_mb: float | None = None
    memory_source: GpuMemorySource | None = None
    memory_percent: float | None = None
    utilization_percent: float | None = None


def _completed_runs() -> Select[tuple[BenchmarkJob]]:
    return (
        select(BenchmarkJob)
        .join(BenchmarkJob.result)
        .where(BenchmarkJob.status == JobStatus.COMPLETED)
        .options(
            contains_eager(BenchmarkJob.result).options(
                # Per-request arrays can be large and are not used here.
                defer(BenchmarkResult.raw_samples),
                defer(BenchmarkResult.raw_ttft_samples),
                defer(BenchmarkResult.request_samples),
            ),
            joinedload(BenchmarkJob.model).load_only(ModelEntry.name, ModelEntry.provider),
            joinedload(BenchmarkJob.inference_engine).load_only(
                InferenceEngine.name, InferenceEngine.engine_type, InferenceEngine.is_demo
            ),
            joinedload(BenchmarkJob.gpu_device).load_only(GpuDevice.name),
            joinedload(BenchmarkJob.quantization_result),
        )
    )


async def list_analytics_runs(
    db: AsyncSession, since: datetime | None, limit: int
) -> tuple[list[AnalyticsRun], int]:
    """The most recent completed runs, oldest first, and how many matched."""
    query = _completed_runs()
    count_query = (
        select(func.count())
        .select_from(BenchmarkJob)
        .join(BenchmarkJob.result)
        .where(BenchmarkJob.status == JobStatus.COMPLETED)
    )
    if since is not None:
        query = query.where(BenchmarkJob.created_at >= since)
        count_query = count_query.where(BenchmarkJob.created_at >= since)
    query = query.order_by(BenchmarkJob.created_at.desc(), BenchmarkJob.id).limit(limit)
    jobs = list((await db.execute(query)).scalars().all())
    total = (await db.execute(count_query)).scalar_one()
    return await _to_runs(db, jobs[::-1]), total


async def get_analytics_runs(db: AsyncSession, run_ids: list[uuid.UUID]) -> list[AnalyticsRun]:
    wanted = set(run_ids)
    query = (
        _completed_runs()
        .where(BenchmarkJob.id.in_(wanted))
        .order_by(BenchmarkJob.created_at, BenchmarkJob.id)
    )
    jobs = list((await db.execute(query)).scalars().all())
    if missing := len(wanted) - len(jobs):
        raise NotFoundError(f"{missing} of the selected runs do not exist or are not completed")
    return await _to_runs(db, jobs)


async def _evaluation_scores(
    db: AsyncSession, model_ids: set[uuid.UUID]
) -> dict[ConfigKey, list[QualityScore]]:
    """Latest pass rate per dataset for each model + engine + quantization.
    Only deterministic checks count; similarity and judge scores do not
    measure correctness (see docs/quality-evaluation.md)."""
    rows = await db.execute(
        select(
            EvaluationRun.model_id,
            EvaluationRun.inference_engine_id,
            EvaluationRun.quantization,
            EvaluationRun.summary,
            EvaluationDataset.id,
            EvaluationDataset.name,
        )
        .join(EvaluationDataset, EvaluationDataset.id == EvaluationRun.dataset_id)
        .where(
            EvaluationRun.status == JobStatus.COMPLETED,
            EvaluationRun.model_id.in_(model_ids),
        )
        .order_by(EvaluationRun.created_at)
    )
    latest: dict[ConfigKey, dict[uuid.UUID, QualityScore]] = defaultdict(dict)
    for model_id, engine_id, quantization, summary, dataset_id, dataset_name in rows:
        outcomes = (summary or {}).get("outcomes", {})
        passed, failed = outcomes.get("passed", 0), outcomes.get("failed", 0)
        if passed + failed == 0:
            continue
        # Rows are oldest first, so a newer run replaces an older one.
        latest[(model_id, engine_id, _normalize(quantization))][dataset_id] = QualityScore(
            source_key=str(dataset_id),
            source_label=dataset_name,
            score=passed / (passed + failed),
            examples=passed + failed,
        )
    return {key: list(scores.values()) for key, scores in latest.items()}


def _normalize(label: str | None) -> str | None:
    return (label or "").strip().lower() or None


def _is_local(job: BenchmarkJob) -> bool:
    return job.inference_engine.engine_type in LOCALLY_MEASURABLE_LOAD_METRICS


def _metadata(job: BenchmarkJob, key: str) -> dict:
    return ((job.result.hardware_metadata if job.result else None) or {}).get(key) or {}


def _resource_usage(job: BenchmarkJob) -> dict:
    return _metadata(job, "resource_usage")


def _process_gpu_memory(
    job: BenchmarkJob, quantization: QuantizationResult | None
) -> tuple[float | None, GpuMemorySource | None]:
    if quantization and quantization.peak_gpu_memory_mb is not None:
        return quantization.peak_gpu_memory_mb, "process_peak"
    allocated = _resource_usage(job).get("gpu_memory_mb")
    return (allocated, "process_allocated") if allocated is not None else (None, None)


def _gpu_reading(job: BenchmarkJob) -> GpuReading:
    """Prefers the whole-device summary the worker saved with the result. It
    saves one only when its own GPU could describe the run."""
    summary = _metadata(job, "gpu_summary")
    if summary:
        return GpuReading(
            memory_mb=summary.get("peak_memory_mb"),
            memory_source="device_samples",
            memory_percent=summary.get("peak_memory_percent"),
            utilization_percent=summary.get("avg_utilization_percent"),
        )
    if not _is_local(job):
        return GpuReading()
    memory_mb, source = _process_gpu_memory(job, job.quantization_result)
    return GpuReading(memory_mb=memory_mb, memory_source=source)


def _hardware_label(job: BenchmarkJob, gpu: GpuReading) -> str:
    """Never uses the monitoring summary: short runs have none, so the same
    machine would appear as two."""
    if job.gpu_device:
        return job.gpu_device.name
    if job.hardware_configuration and job.hardware_configuration.strip():
        return job.hardware_configuration.strip()
    if not _is_local(job):
        # The recorded metadata describes the worker, not the server.
        return HARDWARE_NOT_RECORDED
    if gpu.memory_mb is not None:
        return _resource_usage(job).get("gpu_name") or "GPU (model not recorded)"
    cpu_count = (job.result.hardware_metadata or {}).get("cpu_count") if job.result else None
    return f"CPU, {cpu_count} cores" if cpu_count else HARDWARE_NOT_RECORDED


def _time_per_output_token(result: BenchmarkResult) -> float | None:
    """Average gap between output tokens after the first one."""
    if not result.successful_requests or not result.ttft_avg_ms:
        return None
    later_tokens = result.total_tokens_generated / result.successful_requests - 1
    if later_tokens <= 0:
        return None
    return max(0.0, result.latency_avg_ms - result.ttft_avg_ms) / later_tokens


# Settings without a value of their own that a vLLM worker can report.
REPORTED_SETTINGS = {
    "num_speculative_tokens_per_batch_size": "token count changes with the load",
    "rejection_sample_method": "lossy acceptance",
}


def _decoding(job: BenchmarkJob) -> str:
    wanted = job.speculative_decoding
    if wanted is None:
        return STANDARD_DECODING
    # What the server reported counts more: it includes what the user left out.
    proof = _metadata(job, CONFIGURATION_KEY)
    speculative = {**wanted, **{key: value for key, value in proof.items() if value is not None}}
    tokens = speculative.get("num_speculative_tokens")
    revisions = {
        "draft revision": speculative.get("draft_revision"),
        "target revision": speculative.get("target_revision"),
    }
    defaults = {"eagle_topk": 1, "num_steps": tokens}
    options = {
        name: value
        for name, value in (speculative.get("engine_options") or {}).items()
        if value != defaults.get(name)
    } | revisions
    parts = [
        speculative.get("method"),
        speculative.get("draft_model"),
        f"{tokens} tokens",
        *(f"{name} {value}" for name, value in sorted(options.items()) if value is not None),
        *(text for name, text in REPORTED_SETTINGS.items() if name in proof.get("undeclared", ())),
    ]
    if not proof:
        # An outdated worker ignores the setting and measures a standard run.
        parts.append("not confirmed by the worker")
    return ", ".join(map(str, parts))


def _run_source(job: BenchmarkJob) -> RunSource:
    if job.load_test_id:
        return "load_test"
    return "quantization" if job.quantization_comparison_id else "benchmark"


def _is_failed_answer(answer: str | None) -> bool:
    return answer is None or answer.startswith(FAILED_ANSWER_PREFIX)


def _quality_scores(job: BenchmarkJob, evaluations: list[QualityScore]) -> list[QualityScore]:
    quick = job.quantization_result
    if quick is None or quick.quality_score is None:
        return evaluations
    prompts = (quick.quality_details or {}).get("per_prompt") or []
    if any(_is_failed_answer(item.get("answer", "")) for item in prompts):
        # The score counts failed generations as wrong answers.
        return evaluations
    return [
        QualityScore(
            source_key=QUICK_CHECK_KEY,
            source_label=QUICK_CHECK_LABEL,
            score=quick.quality_score,
            examples=len(prompts),
        ),
        *evaluations,
    ]


def _build_run(
    job: BenchmarkJob,
    model_label: str,
    evaluations: dict[ConfigKey, list[QualityScore]],
) -> AnalyticsRun:
    result = job.result
    if result is None:
        raise ValueError(f"Benchmark job {job.id} has no result")
    quantization = _normalize(job.quantization)
    gpu = _gpu_reading(job)

    # The worker stores 0 for timings it had no successful request to measure.
    def if_any_succeeded(value: float) -> float | None:
        return value if result.successful_requests else None

    def ttft(value: float) -> float | None:
        return if_any_succeeded(value) if result.ttft_avg_ms else None

    attempted = result.total_requests > 0
    return AnalyticsRun(
        id=job.id,
        created_at=job.created_at,
        source=_run_source(job),
        is_demo=job.is_demo or job.inference_engine.is_demo,
        model_id=job.model_id,
        model=model_label,
        engine_id=job.inference_engine_id,
        engine=job.inference_engine.name,
        engine_type=job.inference_engine.engine_type,
        quantization=quantization,
        hardware=_hardware_label(job, gpu),
        workload=(
            f"{job.prompt_dataset}, {job.input_tokens} in / {job.max_output_tokens} out tokens"
        ),
        input_tokens=job.input_tokens,
        max_output_tokens=job.max_output_tokens,
        concurrency=job.concurrency,
        decoding=_decoding(job),
        total_requests=result.total_requests,
        successful_requests=result.successful_requests,
        failed_requests=result.failed_requests,
        error_rate=result.error_rate if attempted else None,
        throughput_tokens_per_sec=if_any_succeeded(result.throughput_tokens_per_sec),
        requests_per_sec=if_any_succeeded(result.requests_per_sec),
        latency_avg_ms=if_any_succeeded(result.latency_avg_ms),
        latency_p50_ms=if_any_succeeded(result.latency_p50_ms),
        latency_p95_ms=if_any_succeeded(result.latency_p95_ms),
        ttft_avg_ms=ttft(result.ttft_avg_ms),
        ttft_p50_ms=ttft(result.ttft_p50_ms),
        ttft_p95_ms=ttft(result.ttft_p95_ms),
        time_per_output_token_ms=_time_per_output_token(result),
        queue_wait_avg_ms=result.queue_wait_avg_ms if attempted else None,
        queue_wait_p95_ms=result.queue_wait_p95_ms if attempted else None,
        gpu_memory_mb=gpu.memory_mb,
        gpu_memory_source=gpu.memory_source,
        gpu_memory_percent=gpu.memory_percent,
        gpu_utilization_percent=gpu.utilization_percent,
        process_memory_mb=_resource_usage(job).get("memory_mb") if _is_local(job) else None,
        quality=_quality_scores(
            job, evaluations.get((job.model_id, job.inference_engine_id, quantization), [])
        ),
    )


async def _model_labels(db: AsyncSession, jobs: list[BenchmarkJob]) -> dict[uuid.UUID, str]:
    """Model names, with the provider added where two models share a name.
    Checks every model, so a label does not depend on which runs were loaded."""
    models = {job.model_id: job.model for job in jobs}
    names = {model.name for model in models.values()}
    duplicates = await db.execute(
        select(ModelEntry.name)
        .where(ModelEntry.name.in_(names))
        .group_by(ModelEntry.name)
        .having(func.count() > 1)
    )
    shared = set(duplicates.scalars())
    return {
        model_id: f"{model.name} ({model.provider})" if model.name in shared else model.name
        for model_id, model in models.items()
    }


async def _to_runs(db: AsyncSession, jobs: list[BenchmarkJob]) -> list[AnalyticsRun]:
    if not jobs:
        return []
    labels = await _model_labels(db, jobs)
    evaluations = await _evaluation_scores(db, set(labels))
    return [_build_run(job, labels[job.model_id], evaluations) for job in jobs]
