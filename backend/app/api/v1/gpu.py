import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import crud
from app.db.session import get_db
from app.models import GpuDevice
from app.schemas.common import ApiEnvelope
from app.schemas.gpu import (
    CpuSnapshot,
    GpuDeviceRead,
    GpuDeviceSnapshot,
    GpuMonitoringSampleRead,
    GpuMonitorStatus,
    GpuPeakMetrics,
    JobResourceUsage,
)

router = APIRouter(prefix="/gpu", tags=["gpu"])


def _read_device(device: GpuDevice, reporting: set[uuid.UUID]) -> GpuDeviceRead:
    """A device row outlives its machine, so availability comes from recent samples."""
    return GpuDeviceRead.model_validate(device).model_copy(
        update={"is_available": device.id in reporting}
    )


@router.get("/devices", response_model=ApiEnvelope[list[GpuDeviceRead]])
async def list_gpu_devices(
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[GpuDeviceRead]]:
    devices = await crud.list_gpu_devices(db)
    reporting = await crud.reporting_gpu_ids(db)
    return ApiEnvelope(success=True, data=[_read_device(d, reporting) for d in devices])


@router.get("/status", response_model=ApiEnvelope[GpuMonitorStatus])
async def get_gpu_status(db: AsyncSession = Depends(get_db)) -> ApiEnvelope[GpuMonitorStatus]:
    """Whether any NVIDIA GPU is actually reporting via NVML right now.
    Never assumes a GPU exists just because one is configured -- this
    reflects real samples the worker's monitoring service has written."""
    status = await crud.get_gpu_monitor_status(db)
    return ApiEnvelope(success=True, data=GpuMonitorStatus(**status))


@router.get("/devices/{device_id}/snapshot", response_model=ApiEnvelope[GpuDeviceSnapshot])
async def get_gpu_device_snapshot(
    device_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[GpuDeviceSnapshot]:
    device = await crud.get_gpu_device(db, device_id)
    latest = await crud.get_latest_gpu_sample(db, device_id)
    peak = await crud.get_gpu_peak_metrics(db, device_id)
    snapshot = GpuDeviceSnapshot(
        device=_read_device(device, await crud.reporting_gpu_ids(db)),
        current=GpuMonitoringSampleRead.model_validate(latest) if latest else None,
        peak=GpuPeakMetrics(**peak),
    )
    return ApiEnvelope(success=True, data=snapshot)


@router.get(
    "/devices/{device_id}/history", response_model=ApiEnvelope[list[GpuMonitoringSampleRead]]
)
async def get_gpu_device_history(
    device_id: uuid.UUID,
    minutes: int = Query(default=30, gt=0, le=1440),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[list[GpuMonitoringSampleRead]]:
    await crud.get_gpu_device(db, device_id)
    since = datetime.now(UTC) - timedelta(minutes=minutes)
    samples = await crud.get_gpu_history(db, device_id, since)
    return ApiEnvelope(
        success=True, data=[GpuMonitoringSampleRead.model_validate(s) for s in samples]
    )


@router.get("/cpu/snapshot", response_model=ApiEnvelope[CpuSnapshot])
async def get_cpu_snapshot(db: AsyncSession = Depends(get_db)) -> ApiEnvelope[CpuSnapshot]:
    """CPU-only reading, available even on a machine with no GPU at all."""
    latest = await crud.get_latest_cpu_sample(db)
    snapshot = CpuSnapshot(
        recorded_at=latest.recorded_at if latest else None,
        cpu_percent=latest.cpu_percent if latest else None,
        memory_used_mb=latest.cpu_memory_used_mb if latest else None,
        memory_total_mb=latest.cpu_memory_total_mb if latest else None,
    )
    return ApiEnvelope(success=True, data=snapshot)


@router.get("/jobs/{job_id}/usage", response_model=ApiEnvelope[JobResourceUsage])
async def get_job_resource_usage(
    job_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[JobResourceUsage]:
    samples = await crud.get_job_resource_usage(db, job_id)
    peak = await crud.get_job_peak_metrics(db, job_id)
    usage = JobResourceUsage(
        benchmark_job_id=job_id,
        samples=[GpuMonitoringSampleRead.model_validate(s) for s in samples],
        peak=GpuPeakMetrics(**peak),
    )
    return ApiEnvelope(success=True, data=usage)
