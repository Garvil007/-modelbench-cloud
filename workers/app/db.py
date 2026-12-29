from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url

from app.core.config import get_worker_settings

settings = get_worker_settings()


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
