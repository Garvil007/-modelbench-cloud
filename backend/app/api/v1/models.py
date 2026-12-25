import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.huggingface import ModelRegisterFromHF
from app.schemas.models import ModelCreate, ModelRead
from app.services import huggingface_client

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ApiEnvelope[list[ModelRead]])
async def list_models(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[ModelRead]]:
    models = await crud.list_models(db, skip, limit)
    return ApiEnvelope(success=True, data=[ModelRead.model_validate(m) for m in models])


@router.post("", response_model=ApiEnvelope[ModelRead], status_code=201)
async def create_model(
    payload: ModelCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ModelRead]:
    model = await crud.create_model(db, payload)
    return ApiEnvelope(success=True, data=ModelRead.model_validate(model))


@router.get("/{model_id}", response_model=ApiEnvelope[ModelRead])
async def get_model(
    model_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ModelRead]:
    model = await crud.get_model(db, model_id)
    return ApiEnvelope(success=True, data=ModelRead.model_validate(model))


@router.post("/from-huggingface", response_model=ApiEnvelope[ModelRead], status_code=201)
async def register_model_from_huggingface(
    payload: ModelRegisterFromHF, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ModelRead]:
    detail = await huggingface_client.get_model_detail(payload.hf_model_id)
    model = await crud.register_model_from_hf(db, detail, payload.quantization)
    return ApiEnvelope(success=True, data=ModelRead.model_validate(model))
