import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import ConflictError, NotFoundError
from app.models.enums import TERMINAL_STATUSES, JobStatus, ModelSource
from app.models.tables import BenchmarkJob, GpuDevice, InferenceEngine, ModelEntry
from app.schemas.benchmarks import BenchmarkJobCreate
from app.schemas.huggingface import HFModelDetail
from app.schemas.models import ModelCreate


async def list_models(db: AsyncSession, skip: int, limit: int) -> list[ModelEntry]:
    result = await db.execute(
        select(ModelEntry).offset(skip).limit(limit).order_by(ModelEntry.created_at.desc())
    )
    return list(result.scalars().all())


async def create_model(db: AsyncSession, payload: ModelCreate) -> ModelEntry:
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


async def list_inference_engines(db: AsyncSession) -> list[InferenceEngine]:
    result = await db.execute(
        select(InferenceEngine)
        .where(InferenceEngine.is_active.is_(True))
        .order_by(InferenceEngine.name)
    )
    return list(result.scalars().all())


async def get_inference_engine(db: AsyncSession, engine_id: uuid.UUID) -> InferenceEngine:
    engine = await db.get(InferenceEngine, engine_id)
    if engine is None:
        raise NotFoundError(f"Inference engine {engine_id} not found")
    return engine


async def list_gpu_devices(db: AsyncSession) -> list[GpuDevice]:
    result = await db.execute(select(GpuDevice).order_by(GpuDevice.name))
    return list(result.scalars().all())


async def list_benchmark_jobs(
    db: AsyncSession, skip: int, limit: int, status_filter: JobStatus | None
) -> list[BenchmarkJob]:
    query = select(BenchmarkJob).order_by(BenchmarkJob.created_at.desc())
    if status_filter is not None:
        query = query.where(BenchmarkJob.status == status_filter)
    result = await db.execute(query.offset(skip).limit(limit))
    return list(result.scalars().all())


async def create_benchmark_job(db: AsyncSession, payload: BenchmarkJobCreate) -> BenchmarkJob:
    await get_model(db, payload.model_id)

    job = BenchmarkJob(**payload.model_dump(), status=JobStatus.PENDING)
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def get_benchmark_job(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    job = await db.get(BenchmarkJob, job_id)
    if job is None:
        raise NotFoundError(f"Benchmark job {job_id} not found")
    return job


async def mark_job_queued(db: AsyncSession, job: BenchmarkJob, task_id: str) -> BenchmarkJob:
    job.status = JobStatus.QUEUED
    job.celery_task_id = task_id
    await db.commit()
    await db.refresh(job)
    return job


async def cancel_benchmark_job(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    job = await get_benchmark_job(db, job_id)
    if job.status in TERMINAL_STATUSES:
        raise ConflictError(f"Job {job_id} is already {job.status.value} and cannot be cancelled")

    job.status = JobStatus.CANCELLED
    await db.commit()
    await db.refresh(job)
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
