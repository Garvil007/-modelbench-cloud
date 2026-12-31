from redis.asyncio import Redis

from app.core.config import get_settings

settings = get_settings()

# Without a limit, a Redis that accepts connections but does not answer would
# block every request forever.
TIMEOUT_SECONDS = 3

redis_client: Redis = Redis.from_url(
    settings.redis_url,
    decode_responses=True,
    socket_timeout=TIMEOUT_SECONDS,
    socket_connect_timeout=TIMEOUT_SECONDS,
)


async def check_redis_connection() -> bool:
    """Used by the health-check endpoint; returns False instead of raising."""
    try:
        return await redis_client.ping()
    except Exception:
        return False
