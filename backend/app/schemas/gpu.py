import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class GpuDeviceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    vendor: str
    memory_gb: float | None
    compute_capability: str | None
    device_index: int | None
    is_available: bool
    created_at: datetime
