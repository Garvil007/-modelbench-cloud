from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.inference import GenerateRequest, GenerateResult
from app.services.dispatch import ask_worker
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/inference", tags=["inference"])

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

    result = await ask_worker(
        db,
        "inference.generate",
        [str(payload.engine_id), payload.prompt, payload.temperature, payload.max_tokens],
        options,
        timeout_seconds=GENERATE_TIMEOUT_SECONDS,
        label="Generation",
    )
    return ApiEnvelope(success=True, data=GenerateResult(**result))
