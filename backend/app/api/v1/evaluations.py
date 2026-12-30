import logging
import uuid

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import evaluations as crud
from app.db.session import get_db
from app.models.enums import JobStatus
from app.schemas.common import ApiEnvelope
from app.schemas.evaluations import (
    ChangeFilter,
    ComparedExample,
    EvaluatedExample,
    EvaluationComparison,
    EvaluationExampleRead,
    EvaluationResponseRead,
    EvaluationRunCreate,
    EvaluationRunRead,
    Outcome,
    Page,
)
from app.services.evaluation_comparison import compare_runs
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/evaluations", tags=["evaluations"])
logger = logging.getLogger("app.evaluations")


@router.get("", response_model=ApiEnvelope[list[EvaluationRunRead]])
async def list_runs(
    dataset_id: uuid.UUID | None = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[EvaluationRunRead]]:
    runs = await crud.list_runs(db, skip, limit, dataset_id)
    return ApiEnvelope(success=True, data=[EvaluationRunRead.model_validate(r) for r in runs])


@router.post(
    "",
    response_model=ApiEnvelope[EvaluationRunRead],
    status_code=201,
    dependencies=[Depends(limit_jobs)],
)
async def create_run(
    payload: EvaluationRunCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EvaluationRunRead]:
    options = await dispatch_options(db, payload.inference_engine_id, payload.judge_engine_id)
    run = await crud.create_run(db, payload)
    try:
        await run_in_threadpool(
            celery_client.send_task,
            "evaluations.run",
            args=[str(run.id)],
            ignore_result=True,
            **options,
        )
    except Exception as exc:
        logger.exception("Failed to dispatch evaluation run %s", run.id)
        message = "The task queue is unavailable, so the evaluation was not started"
        await crud.finish_run(db, run.id, JobStatus.FAILED, message)
        raise UpstreamServiceError(message, status_code=503) from exc
    return ApiEnvelope(success=True, data=EvaluationRunRead.model_validate(run))


@router.get("/{run_id}", response_model=ApiEnvelope[EvaluationRunRead])
async def get_run(
    run_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EvaluationRunRead]:
    run = await crud.get_run(db, run_id)
    return ApiEnvelope(success=True, data=EvaluationRunRead.model_validate(run))


@router.post("/{run_id}/cancel", response_model=ApiEnvelope[EvaluationRunRead])
async def cancel_run(
    run_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EvaluationRunRead]:
    run = await crud.finish_run(db, run_id, JobStatus.CANCELLED)
    return ApiEnvelope(success=True, data=EvaluationRunRead.model_validate(run))


@router.get("/{run_id}/responses", response_model=ApiEnvelope[Page[EvaluatedExample]])
async def list_responses(
    run_id: uuid.UUID,
    outcome: list[Outcome] = Query(default=[]),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[Page[EvaluatedExample]]:
    rows, total = await crud.list_responses(db, run_id, list(outcome), skip, limit)
    items = [
        EvaluatedExample(
            example=EvaluationExampleRead.model_validate(example),
            response=EvaluationResponseRead.model_validate(response),
        )
        for example, response in rows
    ]
    return ApiEnvelope(success=True, data=Page(items=items, total=total))


@router.get("/{run_id}/comparison", response_model=ApiEnvelope[EvaluationComparison])
async def get_comparison(
    run_id: uuid.UUID,
    baseline_run_id: uuid.UUID | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[EvaluationComparison]:
    """Compares against `baseline_run_id`, or the baseline chosen at creation."""
    run, baseline = await crud.get_comparable_runs(db, run_id, baseline_run_id)
    pairs = await crud.load_example_pairs(db, run.id, baseline.id)
    comparison = EvaluationComparison(
        run=EvaluationRunRead.model_validate(run),
        baseline=EvaluationRunRead.model_validate(baseline),
        **compare_runs(run, baseline, pairs),
    )
    return ApiEnvelope(success=True, data=comparison)


@router.get("/{run_id}/comparison/examples", response_model=ApiEnvelope[Page[ComparedExample]])
async def list_compared_examples(
    run_id: uuid.UUID,
    baseline_run_id: uuid.UUID | None = Query(default=None),
    change: ChangeFilter = Query(default="all"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[Page[ComparedExample]]:
    run, baseline = await crud.get_comparable_runs(db, run_id, baseline_run_id)
    rows, total = await crud.list_compared_examples(db, run.id, baseline.id, change, skip, limit)
    items = [
        ComparedExample(
            example=EvaluationExampleRead.model_validate(example),
            response=EvaluationResponseRead.model_validate(response),
            baseline=EvaluationResponseRead.model_validate(base),
        )
        for example, response, base in rows
    ]
    return ApiEnvelope(success=True, data=Page(items=items, total=total))
