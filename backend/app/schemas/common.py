from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ApiEnvelope(BaseModel, Generic[T]):
    """Consistent response envelope used by every API endpoint."""

    success: bool
    data: T | None = None
    error: str | None = None
