from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.engines.speculative import SpeculativeConfig


class EngineType(str, enum.Enum):
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    SGLANG = "sglang"
    LLAMACPP = "llamacpp"


@dataclass
class EngineConfig:
    """Connection/runtime configuration for one inference engine instance.

    `model_path` is used by the local Transformers engine (a Hugging Face
    repo id or a local directory). `endpoint_url` is used by the remote
    vLLM / SGLang adapters, which talk to an already-running server rather
    than loading anything themselves.
    """

    engine_type: EngineType
    name: str
    model_path: str | None = None
    endpoint_url: str | None = None
    api_key: str | None = None
    dtype: str = "auto"
    device: str = "auto"
    timeout_seconds: float = 30.0
    max_retries: int = 2
    # Quantization method label (fp32/fp16/bf16/int8/int4/awq/gptq). Only the
    # Transformers engine actually applies this when loading; for the
    # remote vLLM/SGLang adapters it is informational only (whatever the
    # already-running server was started with).
    quantization: str | None = None
    # Set if the server has to run speculative decoding. None for a standard run.
    speculative: SpeculativeConfig | None = None
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts from the engine's own tokenizer."""

    input_tokens: int
    output_tokens: int


@dataclass
class GenerationRequest:
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 1.0
    stop: list[str] | None = None
    # Only honored by adapters with `supports_seed`.
    seed: int | None = None
    # Called at most once per stream, if the engine reports its token counts.
    on_usage: Callable[[TokenUsage], None] | None = None


@dataclass
class GenerationResult:
    text: str
    tokens_generated: int | None
    finish_reason: str | None
    generation_time_ms: float


@dataclass
class ModelInfo:
    name: str
    engine_type: EngineType
    device: str | None = None
    dtype: str | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class HealthStatus:
    healthy: bool
    detail: str | None = None
    checked_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class ResourceUsage:
    cpu_percent: float | None = None
    memory_mb: float | None = None
    gpu_memory_mb: float | None = None
    gpu_utilization_percent: float | None = None
    gpu_name: str | None = None
    recorded_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class LoadMetrics:
    """Measurements taken around `load_model()`. Every field is None when
    the engine can't genuinely measure it (e.g. a remote vLLM/SGLang
    server, whose loading happened elsewhere, before this process ever
    connected to it) -- never a guessed or extrapolated number."""

    load_time_seconds: float | None = None
    gpu_memory_mb: float | None = None
    peak_gpu_memory_mb: float | None = None
    model_size_disk_gb: float | None = None


class EngineError(Exception):
    """Base class for all inference-engine errors."""


class EngineNotAvailableError(EngineError):
    """Raised when an engine's runtime dependency isn't installed, or its
    configuration is incomplete. Lets the system degrade gracefully instead
    of requiring every engine's dependencies on every machine."""


class EngineConnectionError(EngineError):
    """Raised when a remote engine's endpoint can't be reached."""


class EngineNotFoundError(EngineConnectionError):
    """Raised when the server does not have the requested address or model."""


class EngineGenerationError(EngineError):
    """Raised when generation itself fails (bad request, server error)."""


class EngineTimeoutError(EngineError):
    """Raised when a request exceeds the configured timeout."""
