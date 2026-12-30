import asyncio
import logging

import celery.exceptions
from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.inference import GenerateRequest, GenerateResult
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/inference", tags=["inference"])
logger = logging.getLogger("app.inference")

GENERATE_TIMEOUT_SECONDS = 120


@router.post(
    "/generate", response_model=ApiEnvelope[GenerateResult], dependencies=[Depends(limit_jobs)]
)
async def generate(
    payload: GenerateRequest, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[GenerateResult]:
    """Playground "Generate" action.

    Dispatches the real generation call to the Celery worker — which owns
    every engine adapter, including local model loading for Transformers —
    and waits for the result. FastAPI never loads a model or talks to an
    engine directly, keeping GPU workers independent from the API process.
    """
    await crud.get_model(db, payload.model_id)
    options = await dispatch_options(db, payload.engine_id)

    args = [str(payload.engine_id), payload.prompt, payload.temperature, payload.max_tokens]
    try:
        async_result = await run_in_threadpool(
            celery_client.send_task, "inference.generate", args=args, **options
        )
    except Exception as exc:
        logger.exception("Failed to dispatch a generation")
        raise UpstreamServiceError(
            "The job queue is not reachable, so nothing was generated", status_code=503
        ) from exc
    try:
        result = await asyncio.to_thread(async_result.get, timeout=GENERATE_TIMEOUT_SECONDS)
    except celery.exceptions.TimeoutError as exc:
        raise UpstreamServiceError(
            "Generation timed out waiting for the inference worker", status_code=504
        ) from exc
    except Exception as exc:  # noqa: BLE001 - logged in full server-side only
        logger.error("Generation failed for engine %s (%s)", payload.engine_id, type(exc).__name__)
        raise UpstreamServiceError(
            "Generation failed on the inference worker", status_code=502
        ) from exc

    return ApiEnvelope(success=True, data=GenerateResult(**result))
