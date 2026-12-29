from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEVELOPMENT_JWT_SECRET = "development-only-secret-do-not-use-in-production"
MIN_JWT_SECRET_LENGTH = 32
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Settings(BaseSettings):
    """Application configuration, sourced from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        # Startup errors go to the logs, and the input holds passwords.
        hide_input_in_errors=True,
    )

    app_name: str = "ModelBench Cloud API"
    environment: Literal["development", "test", "production"] = Field(default="development")
    debug: bool = Field(default=False)

    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    database_url: str = Field(
        default="postgresql+asyncpg://modelbench:modelbench@localhost:5432/modelbench"
    )
    # Managed databases often allow few connections. The total per API process
    # is the pool size plus the overflow.
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    redis_url: str = Field(default="redis://localhost:6379/0")

    log_level: str = Field(default="INFO")

    jwt_secret: SecretStr = Field(default=SecretStr(DEVELOPMENT_JWT_SECRET))
    jwt_ttl_minutes: int = Field(default=720, ge=1)

    rate_limit_per_minute: int = Field(default=300, ge=1)
    rate_limit_jobs_per_minute: int = Field(default=20, ge=1)
    rate_limit_login_per_minute: int = Field(default=10, ge=1)

    max_request_bytes: int = Field(default=1024 * 1024, ge=1)
    # Dataset uploads allow 5 million characters, which JSON escaping enlarges.
    max_dataset_request_bytes: int = Field(default=16 * 1024 * 1024, ge=1)

    huggingface_api_base: str = Field(default="https://huggingface.co")
    huggingface_token: str | None = Field(default=None)
    huggingface_search_cache_ttl_seconds: int = Field(default=300)
    huggingface_detail_cache_ttl_seconds: int = Field(default=3600)

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @model_validator(mode="after")
    def _refuse_unsafe_production(self) -> "Settings":
        """A misconfigured production API must not start at all."""
        if not self.is_production:
            return self
        problems = []
        secret = self.jwt_secret.get_secret_value()
        if secret == DEVELOPMENT_JWT_SECRET or len(secret) < MIN_JWT_SECRET_LENGTH:
            problems.append(
                f"JWT_SECRET must be a random value of {MIN_JWT_SECRET_LENGTH}+ characters"
            )
        if self.debug:
            problems.append("DEBUG must be false")
        if not self.cors_origins:
            problems.append("CORS_ORIGINS must list the frontend origin")
        for origin in self.cors_origins:
            if not _is_public_https_origin(origin):
                problems.append(
                    f"CORS_ORIGINS entry {origin!r} must look like https://app.example.com"
                )
        if problems:
            raise ValueError("Unsafe production configuration: " + "; ".join(problems))
        return self


def _is_public_https_origin(origin: str) -> bool:
    parts = urlsplit(origin)
    return (
        parts.scheme == "https"
        and bool(parts.hostname)
        and "*" not in origin
        and parts.hostname not in LOCAL_HOSTS
        and origin == f"https://{parts.netloc}"
    )


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance so env parsing happens once per process."""
    return Settings()
