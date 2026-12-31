import uuid
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models import EngineType
from app.schemas.common import Trimmed


class EngineCreate(BaseModel):
    """The worker has the last word: it only loads models and contacts hosts on
    its own allowlists (ALLOWED_MODEL_IDS, ALLOWED_ENGINE_HOSTS)."""

    model_config = ConfigDict(protected_namespaces=())

    name: Trimmed = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=5000)
    engine_type: EngineType
    model_path: str | None = Field(default=None, min_length=1, max_length=500)
    endpoint_url: str | None = Field(default=None, max_length=500)
    # A reference to a variable on the worker, so that no key is ever stored here.
    api_key: str | None = Field(
        default=None, max_length=200, pattern=r"^env:ENGINE_API_KEY[A-Z0-9_]*$"
    )
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    device: str = Field(default="auto", pattern=r"^(auto|cpu|cuda(:\d+)?)$")
    timeout_seconds: int = Field(default=120, ge=1, le=3600)
    max_retries: int = Field(default=1, ge=0, le=10)
    # Set for a server that does not run a real model. Its runs count as demo data.
    is_demo: bool = False

    @model_validator(mode="after")
    def _check_target(self) -> "EngineCreate":
        if self.engine_type == EngineType.TRANSFORMERS:
            if not self.model_path or self.endpoint_url:
                raise ValueError("A transformers engine needs a model_path and no endpoint_url")
            return self
        url = urlsplit(self.endpoint_url or "")
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("A vllm, sglang or llamacpp engine needs an http(s) endpoint_url")
        try:
            _ = url.port
        except ValueError as exc:
            raise ValueError("endpoint_url has an invalid port") from exc
        if url.username or url.password:
            raise ValueError("endpoint_url must not contain credentials; use api_key")
        return self


class InferenceEngineRead(BaseModel):
    """Leaves out the endpoint address and API key: they belong to the internal
    network of the workers."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    version: str | None
    description: str | None
    engine_type: EngineType
    model_path: str | None
    dtype: str
    device: str
    timeout_seconds: int
    max_retries: int
    is_active: bool
    is_demo: bool
    created_at: datetime
    # Set while the engine cannot run, e.g. it needs a GPU worker.
    unavailable_reason: str | None = None


class EngineHealthRead(BaseModel):
    engine_id: uuid.UUID
    healthy: bool
    detail: str | None
