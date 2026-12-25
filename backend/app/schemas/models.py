import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    provider: str = Field(min_length=1, max_length=100)
    family: str | None = Field(default=None, max_length=100)
    parameters_billion: float | None = Field(default=None, gt=0)
    context_length: int | None = Field(default=None, gt=0)
    description: str | None = None


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    provider: str
    family: str | None
    parameters_billion: float | None
    context_length: int | None
    description: str | None
    created_at: datetime
    updated_at: datetime
