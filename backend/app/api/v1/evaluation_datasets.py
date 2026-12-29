import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.crud import evaluations as crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.evaluations import (
    EvaluationDatasetCreate,
    EvaluationDatasetRead,
    EvaluationExampleRead,
    Page,
)

router = APIRouter(prefix="/evaluation-datasets", tags=["evaluations"])


@router.get("", response_model=ApiEnvelope[list[EvaluationDatasetRead]])
async def list_datasets(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[EvaluationDatasetRead]]:
    datasets = await crud.list_datasets(db, skip, limit)
    return ApiEnvelope(
        success=True, data=[EvaluationDatasetRead.model_validate(d) for d in datasets]
    )


@router.post("", response_model=ApiEnvelope[EvaluationDatasetRead], status_code=201)
async def create_dataset(
    payload: EvaluationDatasetCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EvaluationDatasetRead]:
    dataset = await crud.create_dataset(db, payload)
    return ApiEnvelope(success=True, data=EvaluationDatasetRead.model_validate(dataset))


@router.get("/{dataset_id}", response_model=ApiEnvelope[EvaluationDatasetRead])
async def get_dataset(
    dataset_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[EvaluationDatasetRead]:
    dataset = await crud.get_dataset(db, dataset_id)
    return ApiEnvelope(success=True, data=EvaluationDatasetRead.model_validate(dataset))


@router.get("/{dataset_id}/examples", response_model=ApiEnvelope[Page[EvaluationExampleRead]])
async def list_examples(
    dataset_id: uuid.UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[Page[EvaluationExampleRead]]:
    examples, total = await crud.list_examples(db, dataset_id, skip, limit)
    items = [EvaluationExampleRead.model_validate(e) for e in examples]
    return ApiEnvelope(success=True, data=Page(items=items, total=total))


@router.delete(
    "/{dataset_id}", response_model=ApiEnvelope[None], dependencies=[Depends(require_admin)]
)
async def delete_dataset(
    dataset_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[None]:
    """Administrators only, and only datasets no run has used."""
    await crud.delete_dataset(db, dataset_id)
    return ApiEnvelope(success=True)
