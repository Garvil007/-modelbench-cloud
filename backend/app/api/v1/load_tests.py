import logging
import os
import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.core.celery_client import celery_client
from app.crud import crud
from app.db.session import get_db
from app.schemas.benchmarks import BenchmarkJobRead, BenchmarkResultRead
from app.schemas.common import ApiEnvelope
from app.schemas.load_tests import (
    ConcurrencyLevelResult,
    LoadTestCreate,
    LoadTestDetail,
    LoadTestRead,
)
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/load-tests", tags=["load-tests"])
logger = logging.getLogger("app.load_tests")

SUGGESTED_CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]


@router.get("/concurrency-options", response_model=ApiEnvelope[list[int]])
async def get_concurrency_options() -> ApiEnvelope[list[int]]:
    """Suggested concurrency levels, capped to this machine's CPU count so a
    sweep isn't configured far beyond what the box can actually schedule.
    A real GPU-serving box has no such constraint, but this worker runs
    client-side asyncio tasks that do contend for local CPU/network."""
    cap = max(SUGGESTED_CONCURRENCY_LEVELS[0], (os.cpu_count() or 4) * 8)
    options = [lvl for lvl in SUGGESTED_CONCURRENCY_LEVELS if lvl <= cap]
    return ApiEnvelope(success=True, data=options or SUGGESTED_CONCURRENCY_LEVELS[:1])


@router.get("", response_model=ApiEnvelope[list[LoadTestRead]])
async def list_load_tests(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[LoadTestRead]]:
    tests = await crud.list_load_tests(db, skip, limit)
    return ApiEnvelope(success=True, data=[LoadTestRead.model_validate(t) for t in tests])


@router.post(
    "",
    response_model=ApiEnvelope[LoadTestRead],
    status_code=201,
    dependencies=[Depends(limit_jobs)],
)
async def create_load_test(
    payload: LoadTestCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[LoadTestRead]:
    options = await dispatch_options(db, payload.inference_engine_id)
    load_test = await crud.create_load_test(db, payload)

    try:
        celery_client.send_task("load_tests.run", args=[str(load_test.id)], **options)
        load_test = await crud.mark_load_test_queued(db, load_test)
    except Exception:
        logger.exception("Failed to dispatch load test %s to the task queue", load_test.id)

    return ApiEnvelope(success=True, data=LoadTestRead.model_validate(load_test))


@router.get("/{load_test_id}", response_model=ApiEnvelope[LoadTestRead])
async def get_load_test(
    load_test_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[LoadTestRead]:
    load_test = await crud.get_load_test(db, load_test_id)
    return ApiEnvelope(success=True, data=LoadTestRead.model_validate(load_test))


@router.post("/{load_test_id}/cancel", response_model=ApiEnvelope[LoadTestRead])
async def cancel_load_test(
    load_test_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[LoadTestRead]:
    load_test = await crud.cancel_load_test(db, load_test_id)
    return ApiEnvelope(success=True, data=LoadTestRead.model_validate(load_test))


@router.get("/{load_test_id}/results", response_model=ApiEnvelope[LoadTestDetail])
async def get_load_test_results(
    load_test_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[LoadTestDetail]:
    load_test = await crud.get_load_test_detail(db, load_test_id)
    levels = [
        ConcurrencyLevelResult(
            concurrency=job.concurrency,
            job=BenchmarkJobRead.model_validate(job),
            result=BenchmarkResultRead.model_validate(job.result) if job.result else None,
        )
        for job in load_test.jobs
    ]
    detail = LoadTestDetail(load_test=LoadTestRead.model_validate(load_test), levels=levels)
    return ApiEnvelope(success=True, data=detail)
