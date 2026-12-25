from pydantic import BaseModel


class HealthStatus(BaseModel):
    status: str
    database: bool
    redis: bool
