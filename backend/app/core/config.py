from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, sourced from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "ModelBench Cloud API"
    environment: str = Field(default="development")
    debug: bool = Field(default=True)

    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    database_url: str = Field(
        default="postgresql+asyncpg://modelbench:modelbench@localhost:5432/modelbench"
    )
    redis_url: str = Field(default="redis://localhost:6379/0")

    log_level: str = Field(default="INFO")

    huggingface_api_base: str = Field(default="https://huggingface.co")
    huggingface_token: str | None = Field(default=None)
    huggingface_search_cache_ttl_seconds: int = Field(default=300)
    huggingface_detail_cache_ttl_seconds: int = Field(default=3600)


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance so env parsing happens once per process."""
    return Settings()
