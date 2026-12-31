import logging
import time
from collections.abc import Callable

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import InterfaceError, OperationalError

from app.core.config import get_worker_settings

settings = get_worker_settings()
logger = logging.getLogger(__name__)

# About half a minute, enough for a database restart.
RETRY_DELAYS_SECONDS = (1, 2, 4, 8, 16)


def sync_database_url(url: str) -> URL:
    """Accepts the URL a managed Postgres provider shows, or the API's."""
    parsed = make_url(url)
    query = {k: v for k, v in parsed.query.items() if k != "ssl"}
    if "ssl" in parsed.query:
        query["sslmode"] = parsed.query["ssl"]
    return parsed.set(drivername="postgresql+psycopg2", query=query)


engine = create_engine(
    sync_database_url(settings.database_url), pool_pre_ping=True, pool_size=2, max_overflow=2
)


def retry_database[T](query: Callable[[], T]) -> T:
    """Repeats a query while the database is unreachable, so that a short outage
    does not throw away finished measurements. The connection can also break
    after a commit, so `query` must be safe to repeat."""
    for delay in RETRY_DELAYS_SECONDS:
        try:
            return query()
        except (OperationalError, InterfaceError) as exc:
            logger.warning("Database query failed (%s); trying again", type(exc.orig).__name__)
            time.sleep(delay)
    return query()
