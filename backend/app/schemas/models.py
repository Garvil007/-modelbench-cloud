import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import ModelSource


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    provider: str = Field(min_length=1, max_length=100)
    family: str | None = Field(default=None, max_length=100)
    parameters_billion: float | None = Field(default=None, gt=0)
    context_length: int | None = Field(default=None, gt=0)
    description: str | None = Field(default=None, max_length=5000)


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    provider: str
    family: str | None
    parameters_billion: float | None
    context_length: int | None
    description: str | None
    source: ModelSource
    hf_model_id: str | None
    author: str | None
    architecture: str | None
    task: str | None
    license: str | None
    downloads: int | None
    tags: list[str] | None
    model_format: str | None
    quantization_formats: list[str] | None
    selected_quantization: str | None
    model_url: str | None
    estimated_memory_gb: float | None
    created_at: datetime
    updated_at: datetime
