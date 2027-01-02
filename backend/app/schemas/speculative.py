import uuid
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints

from app.models.enums import CompatibilityStatus, EngineType, SpeculativeMethod

# Far above what pays off. Engines that allow more reserve memory for it.
MAX_SPECULATIVE_TOKENS = 64
# The key in benchmark_configurations.extra_params and in the metadata of a
# result. Must match the worker (workers/app/engines/speculative.py).
CONFIGURATION_KEY = "speculative_decoding"

# No control characters: the database refuses some, and the others would break
# the command that is shown for copying.
PRINTABLE = r"^[^\x00-\x1f\x7f]*$"
ModelName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=500, pattern=PRINTABLE),
]
Revision = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=255, pattern=PRINTABLE),
]


class HardwareRequirements(BaseModel):
    """What the user knows the server needs. Compared with the chosen GPU."""

    model_config = ConfigDict(extra="forbid")

    min_gpu_memory_gb: float | None = Field(default=None, gt=0, le=10_000)


class SpeculativeDecodingConfig(BaseModel):
    """The speculative decoding that the engine's server was started with. A
    server cannot change it later, so this describes and never switches it: the
    worker refuses to measure a server that runs something else."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    method: SpeculativeMethod | None = None
    # Defaults to the model that the engine or the registered model names.
    target_model: ModelName | None = None
    target_revision: Revision | None = None
    draft_model: ModelName | None = None
    draft_revision: Revision | None = None
    # Tokens that the draft proposes per verification step, for every engine.
    # Strict, because `true` would otherwise count as one token.
    num_speculative_tokens: int | None = Field(
        default=None, ge=1, le=MAX_SPECULATIVE_TOKENS, strict=True
    )
    # Settings that only one engine has. Which ones exist is part of its capabilities.
    engine_options: dict[str, StrictInt] = Field(default_factory=dict, max_length=10)
    hardware_requirements: HardwareRequirements = Field(default_factory=HardwareRequirements)


class SpeculativeDecodingRead(BaseModel):
    """As it was saved with a run. Without the limits for new runs: a single
    old run that breaks a newer rule would make the whole list unreadable."""

    enabled: bool = False
    method: str | None = None
    target_model: str | None = None
    target_revision: str | None = None
    draft_model: str | None = None
    draft_revision: str | None = None
    num_speculative_tokens: int | None = None
    engine_options: dict[str, int] = {}
    hardware_requirements: dict[str, float | None] = {}
    compatibility: str = CompatibilityStatus.UNVERIFIED.value
    compatibility_notes: list[str] = []


class SpeculativeIssue(BaseModel):
    """A reason why this configuration cannot run."""

    field: str
    message: str


class SpeculativeCheckRequest(BaseModel):
    model_id: uuid.UUID
    inference_engine_id: uuid.UUID
    gpu_device_id: uuid.UUID | None = None
    speculative_decoding: SpeculativeDecodingConfig


class SpeculativeCheckRead(BaseModel):
    is_valid: bool
    compatibility: CompatibilityStatus
    issues: list[SpeculativeIssue]
    notes: list[str]
    target_model: str | None
    # How to start a server with exactly this configuration.
    launch_command: str | None


class EngineOptionRead(BaseModel):
    name: str
    label: str
    hint: str
    min: int
    max: int


class MethodCapabilityRead(BaseModel):
    method: SpeculativeMethod
    label: str
    status: CompatibilityStatus
    detail: str


class SpeculativeCapabilityRead(BaseModel):
    """What an engine type can do. Says nothing about a particular server."""

    engine_type: EngineType
    is_supported: bool
    engine_version: str | None
    checked_versions: list[str]
    methods: list[MethodCapabilityRead]
    options: list[EngineOptionRead]
    notes: str
    hardware: str
    acceptance_metrics: str | None


class SpeculativeDetectionRead(BaseModel):
    """What a running server reported. Null means that it did not say."""

    engine_id: uuid.UUID
    is_active: bool | None
    source: str | None = None
    engine_version: str | None = None
    method: str | None = None
    draft_model: str | None = None
    num_speculative_tokens: int | None = None
    is_synthetic: bool | None = None
    has_acceptance_metrics: bool = False
    detail: str | None = None
