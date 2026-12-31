from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    """Worker process configuration, sourced from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    redis_url: str = Field(default="redis://localhost:6379/0")
    database_url: str = Field(
        default="postgresql+psycopg2://modelbench:modelbench@localhost:5432/modelbench"
    )
    log_level: str = Field(default="INFO")
    # Which jobs this worker takes. "celery" is everything that needs no GPU.
    worker_queue: Literal["celery", "gpu"] = Field(default="celery")
    # Hugging Face ids the Transformers engine may download and load.
    allowed_model_ids: list[str] = Field(default_factory=lambda: ["sshleifer/tiny-gpt2"])
    # Host names of vLLM/SGLang/llama.cpp servers this worker may connect to.
    allowed_engine_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "host.docker.internal"]
    )
    gpu_monitor_interval_seconds: float = Field(default=5.0)
    gpu_monitor_retention_hours: float = Field(default=24.0)
    # Any model supported by fastembed. Runs record the one they used.
    evaluation_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")


@lru_cache
def get_worker_settings() -> WorkerSettings:
    return WorkerSettings()
