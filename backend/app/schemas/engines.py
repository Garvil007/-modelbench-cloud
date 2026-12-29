import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models import EngineType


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
    created_at: datetime
    # Set while the engine cannot run, e.g. it needs a GPU worker.
    unavailable_reason: str | None = None


class EngineHealthRead(BaseModel):
    engine_id: uuid.UUID
    healthy: bool
    detail: str | None
