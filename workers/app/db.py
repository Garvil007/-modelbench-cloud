from sqlalchemy import create_engine

from app.core.config import get_worker_settings

settings = get_worker_settings()

engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
