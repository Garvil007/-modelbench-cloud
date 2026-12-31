"""Hands work to the workers."""

import asyncio
import logging

import celery.exceptions
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.models import BenchmarkJob, EvaluationRun, LoadTest, QuantizationComparison

logger = logging.getLogger("app.dispatch")

QUEUE_UNAVAILABLE = "The job queue is not reachable, so this run was not started"

Run = BenchmarkJob | LoadTest | QuantizationComparison | EvaluationRun


async def dispatch_job(db: AsyncSession, task: str, run: Run, options: dict[str, str]) -> None:
    """The row is saved as queued before this call: changing it afterwards could
    overwrite a status the worker has already set. If the queue is down, marks
    the row failed instead of leaving it queued forever."""
    run_id = str(run.id)
    try:
        await run_in_threadpool(
            celery_client.send_task,
            task,
            args=[run_id],
            # The workers find the message of a waiting run by this id.
            task_id=run_id,
            # The result is read from the database, not from the queue.
            ignore_result=True,
            **options,
        )
    except Exception as exc:
        logger.exception("Failed to dispatch %s for %s", task, run_id)
        await crud.fail_queued_run(db, run, QUEUE_UNAVAILABLE)
        raise UpstreamServiceError(QUEUE_UNAVAILABLE, status_code=503) from exc


async def ask_worker(
    db: AsyncSession,
    task: str,
    args: list[object],
    options: dict[str, str],
    *,
    timeout_seconds: int,
    label: str,
) -> dict:
    """Runs a short task while the caller waits for its result."""
    # Gives the connection back: a few slow engines would otherwise use up the
    # pool and block every other request.
    await db.commit()
    try:
        # Nobody waits for the answer after the timeout, so a busy worker must
        # not work through the abandoned requests later.
        pending = await run_in_threadpool(
            celery_client.send_task, task, args=args, expires=timeout_seconds, **options
        )
    except Exception as exc:
        logger.exception("Failed to dispatch %s", task)
        raise UpstreamServiceError(
            f"{label} is not possible: the job queue is not reachable", status_code=503
        ) from exc
    try:
        return await asyncio.to_thread(pending.get, timeout=timeout_seconds)
    except celery.exceptions.TimeoutError as exc:
        raise UpstreamServiceError(
            f"{label} timed out waiting for the inference worker", status_code=504
        ) from exc
    except Exception as exc:
        # The worker logs the details; its error text can quote internals.
        logger.error("%s failed on the worker (%s)", task, type(exc).__name__)
        raise UpstreamServiceError(
            f"{label} failed on the inference worker", status_code=502
        ) from exc
