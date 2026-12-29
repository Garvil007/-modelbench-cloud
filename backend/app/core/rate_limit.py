import hashlib
import logging
import time

from redis.exceptions import RedisError

from app.core.exceptions import RateLimitedError, UpstreamServiceError
from app.db.redis import redis_client

WINDOW_SECONDS = 60

logger = logging.getLogger("app.rate_limit")


async def enforce_rate_limit(
    scope: str, identity: str, limit: int, *, fail_closed: bool = False
) -> None:
    """Counts requests per fixed one-minute window in Redis, so the limit holds
    across API replicas. If Redis is down, `fail_closed` refuses the request."""
    window, elapsed = divmod(int(time.time()), WINDOW_SECONDS)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:32]
    key = f"modelbench:rate:{scope}:{digest}:{window}"
    try:
        async with redis_client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, WINDOW_SECONDS * 2)
            count, _ = await pipe.execute()
    except (RedisError, OSError) as exc:
        logger.error("Rate limiter cannot reach Redis (%s)", type(exc).__name__)
        if fail_closed:
            raise UpstreamServiceError(
                "The service is temporarily unavailable", status_code=503
            ) from exc
        return
    if count > limit:
        raise RateLimitedError(retry_after_seconds=WINDOW_SECONDS - elapsed)
