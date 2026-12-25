from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import crud
from app.db.session import get_db
from app.schemas.common import ApiEnvelope
from app.schemas.gpu import GpuDeviceRead

router = APIRouter(prefix="/gpu", tags=["gpu"])


@router.get("/devices", response_model=ApiEnvelope[list[GpuDeviceRead]])
async def list_gpu_devices(
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[GpuDeviceRead]]:
    devices = await crud.list_gpu_devices(db)
    return ApiEnvelope(success=True, data=[GpuDeviceRead.model_validate(d) for d in devices])
