from datetime import datetime

from pydantic import BaseModel, Field


class HFModelSummary(BaseModel):
    """One Hugging Face Hub search result, as shown on a catalog card."""

    hf_model_id: str
    name: str
    author: str | None
    architecture: str | None
    task: str | None
    license: str | None
    downloads: int | None
    likes: int | None
    tags: list[str]
    is_gated: bool
    is_private: bool
    parameters_billion: float | None
    parameters_estimated: bool
    model_url: str
    last_modified: datetime | None


class HFModelDetail(HFModelSummary):
    """Full metadata for a single Hugging Face model, for the details page."""

    model_formats: list[str]
    quantization_formats: list[str]
    estimated_memory_gb: float | None
    sibling_files: list[str]
    card_summary: str | None


class HFSearchResult(BaseModel):
    items: list[HFModelSummary]
    total: int
    limit: int
    offset: int
    has_more: bool


class ModelRegisterFromHF(BaseModel):
    hf_model_id: str = Field(min_length=3, max_length=255)
    quantization: str | None = Field(default=None, max_length=50)
