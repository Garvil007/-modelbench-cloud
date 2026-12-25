from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.models import ModelCreate, ModelRead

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
