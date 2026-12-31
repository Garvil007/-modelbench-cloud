import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs, require_admin
from app.core.exceptions import UpstreamServiceError
from app.crud import crud
from app.db.session import get_db
from app.models import InferenceEngine
from app.schemas.common import ApiEnvelope
from app.schemas.engines import EngineCreate, EngineHealthRead, InferenceEngineRead
from app.services.dispatch import ask_worker
from app.services.worker_status import (
    GPU_QUEUE,
    GPU_WORKER_MISSING,
    dispatch_options,
    is_worker_online,
    requires_gpu,
)

router = APIRouter(prefix="/engines", tags=["engines"])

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
    try:
        result = await ask_worker(
            db,
            "inference.health_check",
            [str(engine_id)],
            options,
            timeout_seconds=HEALTH_CHECK_TIMEOUT_SECONDS,
            label="The health check",
        )
    except UpstreamServiceError as exc:
        if exc.status_code != 502:
            raise
        result = {"healthy": False, "detail": exc.message}
    health = EngineHealthRead(
        engine_id=engine_id, healthy=result["healthy"], detail=result.get("detail")
    )
    return ApiEnvelope(success=True, data=health)
