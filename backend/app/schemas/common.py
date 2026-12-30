from typing import Annotated, Generic, TypeVar

from pydantic import BaseModel, StringConstraints

# A name made only of spaces is as good as no name.
Trimmed = Annotated[str, StringConstraints(strip_whitespace=True)]

T = TypeVar("T")


class ApiEnvelope(BaseModel, Generic[T]):
    """Consistent response envelope used by every API endpoint."""

    success: bool
    data: T | None = None
    error: str | None = None
