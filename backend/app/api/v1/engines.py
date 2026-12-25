import asyncio
import logging
import uuid

import celery.exceptions
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.engines import EngineHealthRead, InferenceEngineRead

router = APIRouter(prefix="/engines", tags=["engines"])
logger = logging.getLogger("app.engines")

HEALTH_CHECK_TIMEOUT_SECONDS = 60


@router.get("", response_model=ApiEnvelope[list[InferenceEngineRead]])
async def list_engines(
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[InferenceEngineRead]]:
    engines = await crud.list_inference_engines(db)
    return ApiEnvelope(success=True, data=[InferenceEngineRead.model_validate(e) for e in engines])


@router.get("/{engine_id}", response_model=ApiEnvelope[InferenceEngineRead])
async def get_engine(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[InferenceEngineRead]:
    engine = await crud.get_inference_engine(db, engine_id)
    return ApiEnvelope(success=True, data=InferenceEngineRead.model_validate(engine))


@router.get("/{engine_id}/health", response_model=ApiEnvelope[EngineHealthRead])
async def check_engine_health(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EngineHealthRead]:
    """Dispatches a real health check to the worker (which owns every engine
    adapter) and waits briefly for the result. Never reports "healthy"
    without this live round trip."""
    await crud.get_inference_engine(db, engine_id)

    async_result = celery_client.send_task("inference.health_check", args=[str(engine_id)])
    try:
        result = await asyncio.to_thread(async_result.get, timeout=HEALTH_CHECK_TIMEOUT_SECONDS)
    except celery.exceptions.TimeoutError as exc:
        raise UpstreamServiceError(
            "Health check timed out waiting for the inference worker", status_code=504
        ) from exc
    except Exception as exc:  # noqa: BLE001 - logged in full server-side only
        logger.error("Health check failed for engine %s (%s)", engine_id, type(exc).__name__)
        return ApiEnvelope(
            success=True,
            data=EngineHealthRead(
                engine_id=engine_id,
                healthy=False,
                detail="Health check failed on the inference worker",
            ),
        )

    return ApiEnvelope(
        success=True,
        data=EngineHealthRead(
            engine_id=engine_id, healthy=result["healthy"], detail=result.get("detail")
        ),
    )
