from fastapi import APIRouter, Query

from app.schemas.common import ApiEnvelope
from app.schemas.huggingface import HFModelDetail, HFSearchResult
from app.services import huggingface_client

router = APIRouter(prefix="/huggingface", tags=["huggingface"])


@router.get("/models", response_model=ApiEnvelope[HFSearchResult])
async def search_huggingface_models(
    q: str | None = Query(
        default=None, max_length=200, description="Free-text search over model name/id"
    ),
    task: str | None = Query(
        default=None, max_length=100, description="Pipeline task, e.g. text-generation"
    ),
    architecture: str | None = Query(
        default=None, max_length=100, description="Substring match on architecture"
    ),
    min_params: float | None = Query(
        default=None, ge=0, description="Minimum parameters (billions)"
    ),
    max_params: float | None = Query(
        default=None, ge=0, description="Maximum parameters (billions)"
    ),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ApiEnvelope[HFSearchResult]:
    result = await huggingface_client.search_models(
        query=q,
        task=task,
        architecture=architecture,
        min_params_billion=min_params,
        max_params_billion=max_params,
        limit=limit,
        offset=offset,
    )
    return ApiEnvelope(success=True, data=result)


@router.get("/models/{hf_model_id:path}", response_model=ApiEnvelope[HFModelDetail])
async def get_huggingface_model(hf_model_id: str) -> ApiEnvelope[HFModelDetail]:
    detail = await huggingface_client.get_model_detail(hf_model_id)
    return ApiEnvelope(success=True, data=detail)
