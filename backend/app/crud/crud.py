import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import ConflictError, NotFoundError
from app.models.enums import TERMINAL_STATUSES, JobStatus
from app.models.tables import BenchmarkJob, GpuDevice, ModelEntry
from app.schemas.benchmarks import BenchmarkJobCreate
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
