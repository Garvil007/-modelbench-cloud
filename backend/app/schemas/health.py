from pydantic import BaseModel


class HealthStatus(BaseModel):
    status: str
    database: bool
    redis: bool
    worker: bool
    gpu_worker: bool
