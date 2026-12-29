"""What a worker agrees to run. Engine rows come from a database that other
services can write to, so the worker checks them against its own configuration
before it downloads a model or connects to a server."""

import os
from urllib.parse import urlsplit

from app.core.config import WorkerSettings
from app.engines.types import EngineConfig, EngineNotAvailableError, EngineType

SECRET_REFERENCE = "env:"
# Only these variables can be referenced. Otherwise a changed row could send
# DATABASE_URL to an engine as its "API key".
SECRET_VARIABLE_PREFIX = "ENGINE_API_KEY"


def check_engine_allowed(config: EngineConfig, settings: WorkerSettings) -> None:
    if config.engine_type == EngineType.TRANSFORMERS:
        # An exact list also rules out local paths.
        if config.model_path not in settings.allowed_model_ids:
            raise EngineNotAvailableError(
                f"Model '{config.model_path}' is not in this worker's ALLOWED_MODEL_IDS"
            )
        return
    url = urlsplit(config.endpoint_url or "")
    if url.scheme not in ("http", "https") or url.hostname not in settings.allowed_engine_hosts:
        raise EngineNotAvailableError(
            f"The address of engine '{config.name}' is not in this worker's ALLOWED_ENGINE_HOSTS"
        )


def resolve_api_key(value: str | None) -> str | None:
    """`env:ENGINE_API_KEY_X` reads the key from the worker's environment, which
    keeps it out of the database."""
    if not value or not value.startswith(SECRET_REFERENCE):
        return value
    name = value.removeprefix(SECRET_REFERENCE)
    if not name.startswith(SECRET_VARIABLE_PREFIX):
        raise EngineNotAvailableError(
            f"An engine API key variable must start with {SECRET_VARIABLE_PREFIX}"
        )
    key = os.environ.get(name)
    if not key:
        raise EngineNotAvailableError(f"{name} is not set on this worker")
    return key
