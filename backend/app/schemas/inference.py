import uuid

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    model_id: uuid.UUID
    engine_id: uuid.UUID
    prompt: str = Field(min_length=1, max_length=8000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=4096)


class GenerateResult(BaseModel):
    text: str
    tokens_generated: int | None
    finish_reason: str | None
    generation_time_ms: float
    wall_time_ms: float
    engine_type: str
    model_name: str
