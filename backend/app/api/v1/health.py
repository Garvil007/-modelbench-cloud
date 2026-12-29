from fastapi import APIRouter

from app.db.redis import check_redis_connection
from app.db.session import check_db_connection
from app.schemas.common import ApiEnvelope
from app.schemas.health import HealthStatus
from app.services.worker_status import CPU_QUEUE, GPU_QUEUE, is_worker_online

router = APIRouter(tags=["health"])


@router.get("/health", response_model=ApiEnvelope[HealthStatus])
async def health_check() -> ApiEnvelope[HealthStatus]:
    """Reports process liveness plus real dependency connectivity.

    Overall status is "degraded" (not "down") when a dependency is
    unreachable, since the API process itself is still serving requests.
    Workers do not affect it: they are deployed separately and a GPU worker
    is optional.
    """
    db_ok = await check_db_connection()
    redis_ok = await check_redis_connection()

    status = "ok" if db_ok and redis_ok else "degraded"

    return ApiEnvelope(
        success=True,
        data=HealthStatus(
            status=status,
            database=db_ok,
            redis=redis_ok,
            worker=redis_ok and await is_worker_online(CPU_QUEUE),
            gpu_worker=redis_ok and await is_worker_online(GPU_QUEUE),
        ),
    )
