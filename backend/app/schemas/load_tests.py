import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import JobStatus, PromptDataset
from app.schemas.benchmarks import BenchmarkJobRead, BenchmarkResultRead

MAX_CONCURRENCY_LEVEL = 1024
MAX_LEVELS_PER_TEST = 12


class LoadTestCreate(BaseModel):
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    name: str | None = Field(default=None, max_length=255)
    concurrency_levels: list[int] = Field(min_length=1, max_length=MAX_LEVELS_PER_TEST)
    input_tokens: int = Field(gt=0, le=1_000_000)
    output_tokens: int = Field(gt=0, le=1_000_000)
    num_requests: int = Field(default=10, gt=0, le=10_000)
    max_output_tokens: int | None = Field(default=None, gt=0, le=1_000_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    prompt_dataset: PromptDataset = "general"

    @field_validator("concurrency_levels")
    @classmethod
    def _validate_levels(cls, levels: list[int]) -> list[int]:
        deduped = sorted({lvl for lvl in levels})
        if not deduped:
            raise ValueError("At least one concurrency level is required")
        if any(lvl < 1 or lvl > MAX_CONCURRENCY_LEVEL for lvl in deduped):
            raise ValueError(f"Concurrency levels must be between 1 and {MAX_CONCURRENCY_LEVEL}")
        return deduped

    @property
    def resolved_max_output_tokens(self) -> int:
        return self.max_output_tokens or self.output_tokens


class LoadTestRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    name: str | None
    concurrency_levels: list[int]
    input_tokens: int
    output_tokens: int
    num_requests: int
    max_output_tokens: int
    temperature: float
    prompt_dataset: str
    current_concurrency: int | None
    status: JobStatus
    # Above 1 if another worker continued the run after its worker had stopped.
    attempt: int
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class ConcurrencyLevelResult(BaseModel):
    concurrency: int
    job: BenchmarkJobRead
    result: BenchmarkResultRead | None


class LoadTestDetail(BaseModel):
    load_test: LoadTestRead
    levels: list[ConcurrencyLevelResult]
