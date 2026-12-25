import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models import EngineType


class InferenceEngineRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    version: str | None
    description: str | None
    engine_type: EngineType
    model_path: str | None
    endpoint_url: str | None
    dtype: str
    device: str
    timeout_seconds: int
    max_retries: int
    is_active: bool
    created_at: datetime


class EngineHealthRead(BaseModel):
    engine_id: uuid.UUID
    healthy: bool
    detail: str | None
