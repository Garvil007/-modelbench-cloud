import asyncio
import logging
import uuid

import celery.exceptions
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs, require_admin
from app.core.celery_client import celery_client
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.db.session import get_db
from app.models import InferenceEngine
from app.schemas.common import ApiEnvelope
from app.schemas.engines import EngineCreate, EngineHealthRead, InferenceEngineRead
from app.services.worker_status import (
    GPU_QUEUE,
    GPU_WORKER_MISSING,
    dispatch_options,
    is_worker_online,
    requires_gpu,
)

router = APIRouter(prefix="/engines", tags=["engines"])
logger = logging.getLogger("app.engines")

HEALTH_CHECK_TIMEOUT_SECONDS = 60


async def _describe(engines: list[InferenceEngine]) -> list[InferenceEngineRead]:
    """Marks GPU engines unavailable while no GPU worker is connected."""
    has_gpu_worker = await is_worker_online(GPU_QUEUE)
    return [
        InferenceEngineRead.model_validate(engine).model_copy(
            update=(
                {"unavailable_reason": GPU_WORKER_MISSING}
                if requires_gpu(engine) and not has_gpu_worker
                else {}
            )
        )
        for engine in engines
    ]


@router.get("", response_model=ApiEnvelope[list[InferenceEngineRead]])
async def list_engines(
    include_disabled: bool = Query(
        default=False, description="Also list disabled engines, to name the engines of old runs"
    ),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[InferenceEngineRead]]:
    engines = await crud.list_inference_engines(db, include_disabled)
    return ApiEnvelope(success=True, data=await _describe(engines))


@router.post(
    "",
    response_model=ApiEnvelope[InferenceEngineRead],
    status_code=201,
    dependencies=[Depends(require_admin)],
)
async def create_engine(
    payload: EngineCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[InferenceEngineRead]:
    engine = await crud.create_inference_engine(db, payload)
    return ApiEnvelope(success=True, data=(await _describe([engine]))[0])


@router.delete(
    "/{engine_id}",
    response_model=ApiEnvelope[InferenceEngineRead],
    dependencies=[Depends(require_admin)],
)
async def disable_engine(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[InferenceEngineRead]:
    engine = await crud.disable_inference_engine(db, engine_id)
    return ApiEnvelope(success=True, data=(await _describe([engine]))[0])


@router.get("/{engine_id}", response_model=ApiEnvelope[InferenceEngineRead])
async def get_engine(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[InferenceEngineRead]:
    engine = await crud.get_inference_engine(db, engine_id)
    return ApiEnvelope(success=True, data=(await _describe([engine]))[0])


@router.get(
    "/{engine_id}/health",
    response_model=ApiEnvelope[EngineHealthRead],
    dependencies=[Depends(limit_jobs)],
)
async def check_engine_health(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EngineHealthRead]:
    """Dispatches a real health check to the worker (which owns every engine
    adapter) and waits briefly for the result. Never reports "healthy"
    without this live round trip."""
    options = await dispatch_options(db, engine_id)

    async_result = celery_client.send_task(
        "inference.health_check", args=[str(engine_id)], **options
    )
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
