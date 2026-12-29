"""Which workers are running right now. Each worker refreshes a Redis key every
few seconds and the key expires on its own, so a stopped worker disappears."""

import uuid

from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, UpstreamServiceError
from app.crud import crud
from app.db.redis import redis_client
from app.models import InferenceEngine

# Must match the worker's settings (workers/app/core/config.py).
CPU_QUEUE = "celery"
GPU_QUEUE = "gpu"
HEARTBEAT_KEY = "modelbench:worker:{queue}"

GPU_WORKER_MISSING = "This engine needs a GPU worker, and none is connected"


async def is_worker_online(queue: str) -> bool:
    try:
        return bool(await redis_client.exists(HEARTBEAT_KEY.format(queue=queue)))
    except (RedisError, OSError):
        return False


def requires_gpu(engine: InferenceEngine) -> bool:
    return engine.device.startswith("cuda")


async def dispatch_options(db: AsyncSession, *engine_ids: uuid.UUID | None) -> dict[str, str]:
    """`send_task` options that route a job for these engines. Refuses a GPU job
    without a GPU worker: it would otherwise wait in the queue unnoticed."""
    engines = [await crud.get_inference_engine(db, i) for i in engine_ids if i is not None]
    for engine in engines:
        if not engine.is_active:
            raise ConflictError(f"Inference engine {engine.name} is disabled")
    if not any(requires_gpu(engine) for engine in engines):
        return {}
    if not await is_worker_online(GPU_QUEUE):
        raise UpstreamServiceError(GPU_WORKER_MISSING, status_code=503)
    return {"queue": GPU_QUEUE}
