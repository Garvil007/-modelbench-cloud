from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    """Worker process configuration, sourced from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    redis_url: str = Field(default="redis://localhost:6379/0")
    database_url: str = Field(
        default="postgresql+psycopg2://modelbench:modelbench@localhost:5432/modelbench"
    )
    log_level: str = Field(default="INFO")
    gpu_monitor_interval_seconds: float = Field(default=5.0)
    gpu_monitor_retention_hours: float = Field(default=24.0)
    # Any model supported by fastembed. Runs record the one they used.
    evaluation_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")


@lru_cache
def get_worker_settings() -> WorkerSettings:
    return WorkerSettings()
