"""Hands a job that is already saved as queued to the workers."""

import logging

from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.models import BenchmarkJob, LoadTest, QuantizationComparison

logger = logging.getLogger("app.dispatch")

QUEUE_UNAVAILABLE = "The job queue is not reachable, so this run was not started"


async def dispatch_job(
    db: AsyncSession,
    task: str,
    job: BenchmarkJob | LoadTest | QuantizationComparison,
    options: dict[str, str],
) -> None:
    """The row is saved as queued before this call: changing it afterwards could
    overwrite a status the worker has already set. Uses the row's id as the
    task id. If the queue is down, marks the row failed instead of leaving it
    queued forever."""
    job_id = str(job.id)
    try:
        await run_in_threadpool(
            celery_client.send_task,
            task,
            args=[job_id],
            task_id=job_id,
            # The result is read from the database, not from the queue.
            ignore_result=True,
            **options,
        )
    except Exception as exc:
        logger.exception("Failed to dispatch %s for %s", task, job_id)
        await crud.fail_job(db, job, QUEUE_UNAVAILABLE)
        raise UpstreamServiceError(QUEUE_UNAVAILABLE, status_code=503) from exc
