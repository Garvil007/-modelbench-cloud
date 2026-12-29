import logging
import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.core.celery_client import celery_client
from app.crud import crud
from app.db.session import get_db
from app.models.enums import JobStatus
from app.schemas.benchmarks import (
    BenchmarkJobCreate,
    BenchmarkJobDetail,
    BenchmarkJobRead,
    BenchmarkMetricRead,
    BenchmarkResultRead,
    EvaluationResultRead,
)
from app.schemas.common import ApiEnvelope
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])
logger = logging.getLogger("app.benchmarks")


@router.get("", response_model=ApiEnvelope[list[BenchmarkJobRead]])
async def list_benchmarks(
    status_filter: JobStatus | None = Query(default=None, alias="status"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[BenchmarkJobRead]]:
    jobs = await crud.list_benchmark_jobs(db, skip, limit, status_filter)
    return ApiEnvelope(success=True, data=[BenchmarkJobRead.model_validate(j) for j in jobs])


@router.post(
    "",
    response_model=ApiEnvelope[BenchmarkJobRead],
    status_code=201,
    dependencies=[Depends(limit_jobs)],
)
async def create_benchmark(
    payload: BenchmarkJobCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[BenchmarkJobRead]:
    options = await dispatch_options(db, payload.inference_engine_id)
    job = await crud.create_benchmark_job(db, payload)

    try:
        async_result = celery_client.send_task("benchmarks.run", args=[str(job.id)], **options)
        job = await crud.mark_job_queued(db, job, async_result.id)
    except Exception:
        logger.exception("Failed to dispatch benchmark job %s to the task queue", job.id)

    return ApiEnvelope(success=True, data=BenchmarkJobRead.model_validate(job))


@router.get("/{job_id}", response_model=ApiEnvelope[BenchmarkJobRead])
async def get_benchmark(
    job_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[BenchmarkJobRead]:
    job = await crud.get_benchmark_job(db, job_id)
    return ApiEnvelope(success=True, data=BenchmarkJobRead.model_validate(job))


@router.post("/{job_id}/cancel", response_model=ApiEnvelope[BenchmarkJobRead])
async def cancel_benchmark(
    job_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[BenchmarkJobRead]:
    job = await crud.cancel_benchmark_job(db, job_id)
    if job.celery_task_id:
        celery_client.control.revoke(job.celery_task_id, terminate=False)
    return ApiEnvelope(success=True, data=BenchmarkJobRead.model_validate(job))


@router.get("/{job_id}/results", response_model=ApiEnvelope[BenchmarkJobDetail])
async def get_benchmark_results(
    job_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[BenchmarkJobDetail]:
    job = await crud.get_benchmark_job_detail(db, job_id)
    detail = BenchmarkJobDetail(
        job=BenchmarkJobRead.model_validate(job),
        result=BenchmarkResultRead.model_validate(job.result) if job.result else None,
        metrics=[BenchmarkMetricRead.model_validate(m) for m in job.metrics],
        evaluation_results=[EvaluationResultRead.model_validate(e) for e in job.evaluation_results],
    )
    return ApiEnvelope(success=True, data=detail)
