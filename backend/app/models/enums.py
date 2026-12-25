import enum


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    QUEUED = "queued"
    INITIALIZING = "initializing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    MEMBER = "member"


class ModelSource(str, enum.Enum):
    MANUAL = "manual"
    HUGGINGFACE = "huggingface"


class EngineType(str, enum.Enum):
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    SGLANG = "sglang"
