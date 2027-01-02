import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import ColumnElement, Float, Integer, Select, cast, desc, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, selectinload

from app.core.exceptions import ConflictError, NotFoundError
from app.models.enums import TERMINAL_STATUSES, JobStatus, ModelSource
from app.models.evaluation_tables import EvaluationRun
from app.models.tables import (
    BenchmarkConfiguration,
    BenchmarkJob,
    GpuDevice,
    GpuMonitoringSample,
    InferenceEngine,
    LoadTest,
    ModelEntry,
    QuantizationComparison,
)
from app.schemas.benchmarks import BenchmarkJobCreate
from app.schemas.engines import EngineCreate
from app.schemas.huggingface import HFModelDetail
from app.schemas.load_tests import LoadTestCreate
from app.schemas.models import ModelCreate
from app.schemas.quantization import QuantizationComparisonCreate

# More points than this are not visible in a chart.
MAX_CHART_SAMPLES = 500


async def list_models(db: AsyncSession, skip: int, limit: int) -> list[ModelEntry]:
    result = await db.execute(
        select(ModelEntry).offset(skip).limit(limit).order_by(ModelEntry.created_at.desc())
    )
    return list(result.scalars().all())


async def create_model(db: AsyncSession, payload: ModelCreate) -> ModelEntry:
    # Held until the commit, so two identical requests cannot both find nothing.
    key = f"{payload.provider}/{payload.name}"
    await db.execute(select(func.pg_advisory_xact_lock(func.hashtext(key))))
    existing = await db.execute(
        select(ModelEntry).where(
            ModelEntry.name == payload.name, ModelEntry.provider == payload.provider
        )
    )
    if existing.scalar_one_or_none() is not None:
        raise ConflictError(
            f"Model '{payload.name}' from provider '{payload.provider}' already exists"
        )

    model = ModelEntry(**payload.model_dump())
    db.add(model)
    await db.commit()
    await db.refresh(model)
    return model


async def get_model(db: AsyncSession, model_id: uuid.UUID) -> ModelEntry:
    model = await db.get(ModelEntry, model_id)
    if model is None:
        raise NotFoundError(f"Model {model_id} not found")
    return model


async def get_model_by_hf_id(db: AsyncSession, hf_model_id: str) -> ModelEntry | None:
    result = await db.execute(select(ModelEntry).where(ModelEntry.hf_model_id == hf_model_id))
    return result.scalar_one_or_none()


async def register_model_from_hf(
    db: AsyncSession, detail: HFModelDetail, quantization: str | None
) -> ModelEntry:
    existing = await get_model_by_hf_id(db, detail.hf_model_id)
    if existing is not None:
        raise ConflictError(f"Model '{detail.hf_model_id}' is already registered")

    model = ModelEntry(
        name=detail.name,
        provider=detail.author or detail.hf_model_id.split("/")[0],
        family=detail.architecture,
        architecture=detail.architecture,
        parameters_billion=detail.parameters_billion,
        description=detail.card_summary,
        source=ModelSource.HUGGINGFACE,
        hf_model_id=detail.hf_model_id,
        author=detail.author,
        task=detail.task,
        license=detail.license,
        downloads=detail.downloads,
        tags=detail.tags,
        model_format=detail.model_formats[0] if detail.model_formats else None,
        quantization_formats=detail.quantization_formats,
        selected_quantization=quantization,
        model_url=detail.model_url,
        estimated_memory_gb=detail.estimated_memory_gb,
    )
    db.add(model)
    await db.commit()
    await db.refresh(model)
    return model


async def create_inference_engine(db: AsyncSession, payload: EngineCreate) -> InferenceEngine:
    existing = await db.scalar(select(InferenceEngine).where(InferenceEngine.name == payload.name))
    if existing is not None:
        state = "" if existing.is_active else " but is disabled"
        raise ConflictError(f"An engine named '{payload.name}' already exists{state}")
    engine = InferenceEngine(**payload.model_dump())
    db.add(engine)
    await db.commit()
    await db.refresh(engine)
    return engine


async def disable_inference_engine(db: AsyncSession, engine_id: uuid.UUID) -> InferenceEngine:
    """Hides an engine from new runs. It is not deleted, because finished runs
    refer to it."""
    engine = await get_inference_engine(db, engine_id)
    engine.is_active = False
    await db.commit()
    await db.refresh(engine)
    return engine


async def list_inference_engines(
    db: AsyncSession, include_disabled: bool = False
) -> list[InferenceEngine]:
    query = select(InferenceEngine).order_by(InferenceEngine.name)
    if not include_disabled:
        query = query.where(InferenceEngine.is_active.is_(True))
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_inference_engine(db: AsyncSession, engine_id: uuid.UUID) -> InferenceEngine:
    engine = await db.get(InferenceEngine, engine_id)
    if engine is None:
        raise NotFoundError(f"Inference engine {engine_id} not found")
    return engine


async def set_engine_version(db: AsyncSession, engine_id: uuid.UUID, version: str) -> None:
    await db.execute(
        update(InferenceEngine).where(InferenceEngine.id == engine_id).values(version=version)
    )
    await db.commit()


# Workers sample every few seconds. A GPU that has been silent this long is
# offline, whatever its last reading said.
GPU_SAMPLE_MAX_AGE = timedelta(seconds=60)


async def reporting_gpu_ids(db: AsyncSession) -> set[uuid.UUID]:
    """GPUs that a connected worker is reporting right now."""
    result = await db.execute(
        select(GpuMonitoringSample.gpu_device_id)
        .where(
            GpuMonitoringSample.gpu_device_id.is_not(None),
            GpuMonitoringSample.recorded_at >= datetime.now(UTC) - GPU_SAMPLE_MAX_AGE,
        )
        .distinct()
    )
    return {device_id for device_id in result.scalars() if device_id is not None}


async def list_gpu_devices(db: AsyncSession) -> list[GpuDevice]:
    result = await db.execute(select(GpuDevice).order_by(GpuDevice.name))
    return list(result.scalars().all())


async def get_gpu_device(db: AsyncSession, device_id: uuid.UUID) -> GpuDevice:
    device = await db.get(GpuDevice, device_id)
    if device is None:
        raise NotFoundError(f"GPU device {device_id} not found")
    return device


async def get_latest_gpu_sample(
    db: AsyncSession, device_id: uuid.UUID
) -> GpuMonitoringSample | None:
    """The current reading, or None once the device has stopped reporting."""
    result = await db.execute(
        select(GpuMonitoringSample)
        .where(
            GpuMonitoringSample.gpu_device_id == device_id,
            GpuMonitoringSample.recorded_at >= datetime.now(UTC) - GPU_SAMPLE_MAX_AGE,
        )
        .order_by(desc(GpuMonitoringSample.recorded_at))
        .limit(1)
    )
    return result.scalar_one_or_none()


async def get_gpu_peak_metrics(db: AsyncSession, device_id: uuid.UUID) -> dict:
    result = await db.execute(
        select(
            func.max(GpuMonitoringSample.gpu_utilization_percent),
            func.max(GpuMonitoringSample.gpu_memory_used_mb),
            func.max(GpuMonitoringSample.gpu_temperature_c),
            func.max(GpuMonitoringSample.power_watts),
            func.min(GpuMonitoringSample.recorded_at),
        ).where(GpuMonitoringSample.gpu_device_id == device_id)
    )
    util, mem, temp, power, since = result.one()
    return {
        "peak_gpu_utilization_percent": util,
        "peak_gpu_memory_used_mb": mem,
        "peak_gpu_temperature_c": temp,
        "peak_power_watts": power,
        "since": since,
    }


def _thinned_out(*conditions: ColumnElement[bool]) -> Select:
    """Samples in order, at most MAX_CHART_SAMPLES of them, evenly spread. A
    plain LIMIT would cut off one end of the time range. The newest sample is
    always included."""
    numbered = (
        select(
            GpuMonitoringSample,
            func.row_number().over(order_by=desc(GpuMonitoringSample.recorded_at)).label("place"),
            func.count().over().label("total"),
        )
        .where(*conditions)
        .subquery()
    )
    sample = aliased(GpuMonitoringSample, numbered)
    step = func.ceil(cast(numbered.c.total, Float) / MAX_CHART_SAMPLES)
    return (
        select(sample)
        .where((numbered.c.place - 1) % cast(step, Integer) == 0)
        .order_by(sample.recorded_at)
    )


async def get_gpu_history(
    db: AsyncSession, device_id: uuid.UUID, since: datetime
) -> list[GpuMonitoringSample]:
    query = _thinned_out(
        GpuMonitoringSample.gpu_device_id == device_id, GpuMonitoringSample.recorded_at >= since
    )
    return list((await db.scalars(query)).all())


async def get_latest_cpu_sample(db: AsyncSession) -> GpuMonitoringSample | None:
    """Most recent sample overall -- CPU fields are captured on every
    sample row regardless of whether a GPU is also present."""
    result = await db.execute(
        select(GpuMonitoringSample).order_by(desc(GpuMonitoringSample.recorded_at)).limit(1)
    )
    return result.scalar_one_or_none()


async def get_gpu_monitor_status(db: AsyncSession) -> dict:
    device_count = len(await reporting_gpu_ids(db))

    last_sample_result = await db.execute(select(func.max(GpuMonitoringSample.recorded_at)))
    last_sample_at = last_sample_result.scalar_one()

    gpu_available = device_count > 0
    reason = None
    if not gpu_available:
        reason = (
            "No connected worker is reporting an NVIDIA GPU (no worker running, "
            "no GPU on its machine, or the driver/NVML is missing)."
        )
    return {
        "gpu_available": gpu_available,
        "device_count": device_count,
        "reason": reason,
        "last_sample_at": last_sample_at,
    }


async def get_job_resource_usage(db: AsyncSession, job_id: uuid.UUID) -> list[GpuMonitoringSample]:
    await get_benchmark_job(db, job_id)
    query = _thinned_out(GpuMonitoringSample.benchmark_job_id == job_id)
    return list((await db.scalars(query)).all())


async def get_job_peak_metrics(db: AsyncSession, job_id: uuid.UUID) -> dict:
    result = await db.execute(
        select(
            func.max(GpuMonitoringSample.gpu_utilization_percent),
            func.max(GpuMonitoringSample.gpu_memory_used_mb),
            func.max(GpuMonitoringSample.gpu_temperature_c),
            func.max(GpuMonitoringSample.power_watts),
            func.min(GpuMonitoringSample.recorded_at),
        ).where(GpuMonitoringSample.benchmark_job_id == job_id)
    )
    util, mem, temp, power, since = result.one()
    return {
        "peak_gpu_utilization_percent": util,
        "peak_gpu_memory_used_mb": mem,
        "peak_gpu_temperature_c": temp,
        "peak_power_watts": power,
        "since": since,
    }


async def list_benchmark_jobs(
    db: AsyncSession, skip: int, limit: int, status_filter: JobStatus | None
) -> list[BenchmarkJob]:
    query = select(BenchmarkJob).order_by(BenchmarkJob.created_at.desc())
    if status_filter is not None:
        query = query.where(BenchmarkJob.status == status_filter)
    result = await db.execute(query.offset(skip).limit(limit))
    return list(result.scalars().all())


async def create_benchmark_job(
    db: AsyncSession,
    payload: BenchmarkJobCreate,
    configuration: BenchmarkConfiguration | None = None,
) -> BenchmarkJob:
    """A `configuration` is saved together with the job."""
    await get_model(db, payload.model_id)

    job = BenchmarkJob(
        **payload.model_dump(exclude={"speculative_decoding"}), status=JobStatus.QUEUED
    )
    if configuration is not None:
        job.configuration = configuration
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def get_benchmark_job(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    job = await db.get(BenchmarkJob, job_id)
    if job is None:
        raise NotFoundError(f"Benchmark job {job_id} not found")
    return job


async def fail_queued_run(
    db: AsyncSession,
    run: BenchmarkJob | LoadTest | QuantizationComparison | EvaluationRun,
    error: str,
) -> None:
    """Only while it is still queued: a message that was reported as not sent
    can have arrived after all, and then the worker's status counts."""
    table = type(run)
    await db.execute(
        update(table)
        .where(table.id == run.id, table.status == JobStatus.QUEUED)
        .values(status=JobStatus.FAILED, error_message=error, completed_at=func.now())
    )
    await db.commit()


async def _cancel(
    db: AsyncSession, row: BenchmarkJob | LoadTest | QuantizationComparison, label: str
) -> None:
    """The status check is part of the UPDATE, so a run that the worker finishes
    at the same moment stays finished."""
    table = type(row)
    row_id = row.id
    cancelled = await db.scalar(
        update(table)
        .where(table.id == row_id, table.status.not_in(TERMINAL_STATUSES))
        .values(status=JobStatus.CANCELLED, completed_at=func.now())
        .returning(table.id)
    )
    await db.commit()
    await db.refresh(row)
    if cancelled is None:
        raise ConflictError(
            f"{label} {row_id} is already {row.status.value} and cannot be cancelled"
        )


async def cancel_benchmark_job(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    job = await get_benchmark_job(db, job_id)
    await _cancel(db, job, "Job")
    return job


async def get_benchmark_job_detail(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    result = await db.execute(
        select(BenchmarkJob)
        .where(BenchmarkJob.id == job_id)
        .options(
            selectinload(BenchmarkJob.result),
            selectinload(BenchmarkJob.metrics),
            selectinload(BenchmarkJob.evaluation_results),
        )
    )
    job = result.scalar_one_or_none()
    if job is None:
        raise NotFoundError(f"Benchmark job {job_id} not found")
    return job


async def create_load_test(db: AsyncSession, payload: LoadTestCreate) -> LoadTest:
    await get_model(db, payload.model_id)
    await get_inference_engine(db, payload.inference_engine_id)

    data = payload.model_dump(exclude={"max_output_tokens"})
    load_test = LoadTest(
        **data,
        max_output_tokens=payload.resolved_max_output_tokens,
        status=JobStatus.QUEUED,
    )
    db.add(load_test)
    await db.commit()
    await db.refresh(load_test)
    return load_test


async def list_load_tests(db: AsyncSession, skip: int, limit: int) -> list[LoadTest]:
    result = await db.execute(
        select(LoadTest).order_by(LoadTest.created_at.desc()).offset(skip).limit(limit)
    )
    return list(result.scalars().all())


async def get_load_test(db: AsyncSession, load_test_id: uuid.UUID) -> LoadTest:
    load_test = await db.get(LoadTest, load_test_id)
    if load_test is None:
        raise NotFoundError(f"Load test {load_test_id} not found")
    return load_test


async def get_load_test_detail(db: AsyncSession, load_test_id: uuid.UUID) -> LoadTest:
    result = await db.execute(
        select(LoadTest)
        .where(LoadTest.id == load_test_id)
        .options(selectinload(LoadTest.jobs).selectinload(BenchmarkJob.result))
    )
    load_test = result.scalar_one_or_none()
    if load_test is None:
        raise NotFoundError(f"Load test {load_test_id} not found")
    return load_test


async def cancel_load_test(db: AsyncSession, load_test_id: uuid.UUID) -> LoadTest:
    load_test = await get_load_test(db, load_test_id)
    await _cancel(db, load_test, "Load test")
    return load_test


async def create_quantization_comparison(
    db: AsyncSession, payload: QuantizationComparisonCreate
) -> QuantizationComparison:
    await get_model(db, payload.model_id)
    await get_inference_engine(db, payload.inference_engine_id)

    data = payload.model_dump(exclude={"max_output_tokens", "quantization_methods"})
    comparison = QuantizationComparison(
        **data,
        quantization_methods=[m.value for m in payload.quantization_methods],
        max_output_tokens=payload.resolved_max_output_tokens,
        status=JobStatus.QUEUED,
    )
    db.add(comparison)
    await db.commit()
    await db.refresh(comparison)
    return comparison


async def list_quantization_comparisons(
    db: AsyncSession, skip: int, limit: int
) -> list[QuantizationComparison]:
    result = await db.execute(
        select(QuantizationComparison)
        .order_by(QuantizationComparison.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_quantization_comparison(
    db: AsyncSession, comparison_id: uuid.UUID
) -> QuantizationComparison:
    comparison = await db.get(QuantizationComparison, comparison_id)
    if comparison is None:
        raise NotFoundError(f"Quantization comparison {comparison_id} not found")
    return comparison


async def get_quantization_comparison_detail(
    db: AsyncSession, comparison_id: uuid.UUID
) -> QuantizationComparison:
    result = await db.execute(
        select(QuantizationComparison)
        .where(QuantizationComparison.id == comparison_id)
        .options(
            selectinload(QuantizationComparison.jobs).selectinload(BenchmarkJob.result),
            selectinload(QuantizationComparison.jobs).selectinload(
                BenchmarkJob.quantization_result
            ),
        )
    )
    comparison = result.scalar_one_or_none()
    if comparison is None:
        raise NotFoundError(f"Quantization comparison {comparison_id} not found")
    return comparison


async def cancel_quantization_comparison(
    db: AsyncSession, comparison_id: uuid.UUID
) -> QuantizationComparison:
    comparison = await get_quantization_comparison(db, comparison_id)
    await _cancel(db, comparison, "Quantization comparison")
    return comparison
