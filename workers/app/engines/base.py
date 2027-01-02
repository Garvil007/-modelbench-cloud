from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.engines.speculative import SpeculativeState
from app.engines.types import (
    EngineConfig,
    GenerationRequest,
    GenerationResult,
    HealthStatus,
    LoadMetrics,
    ModelInfo,
    ResourceUsage,
)


class InferenceEngine(ABC):
    """Common interface every inference engine adapter implements.

    A single instance is constructed with its `EngineConfig`, then driven
    through `initialize()` -> `load_model()` -> one or more `generate()` /
    `generate_stream()` calls -> `shutdown()`.
    """

    # Whether GenerationRequest.seed reaches the sampler.
    supports_seed: bool = False
    # Whether prompts are wrapped in the model's chat template. Engines that
    # differ here send the model different text for the same prompt.
    applies_chat_template: bool = False
    # Whether EngineConfig.quantization decides which weights run. For a server
    # with one fixed model it only describes them.
    selects_quantization: bool = False

    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    @abstractmethod
    async def initialize(self) -> None:
        """Set up connections/clients. Must not raise for missing optional
        dependencies until actually needed — that belongs in load_model()."""

    @abstractmethod
    async def load_model(self) -> None:
        """Load a local model (Transformers) or verify the configured
        remote endpoint serves one (vLLM/SGLang/llama.cpp)."""

    @abstractmethod
    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Run one generation request to completion."""

    @abstractmethod
    def generate_stream(self, request: GenerationRequest) -> AsyncIterator[str]:
        """Yield generated text incrementally, token-by-token or chunk-by-chunk.

        The first item marks the first token, so an adapter must not yield
        before the engine produced one. It may yield an empty string if that
        token is not printable text yet."""

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        """Return static info about the currently loaded/served model."""

    @abstractmethod
    async def get_health(self) -> HealthStatus:
        """Check whether this engine is reachable and ready to serve requests."""

    @abstractmethod
    async def get_resource_usage(self) -> ResourceUsage:
        """Best-effort resource usage snapshot. Fields that can't be
        genuinely measured for this engine are left as None, never guessed."""

    @abstractmethod
    async def shutdown(self) -> None:
        """Release any held resources (model memory, HTTP connections)."""

    async def detect_speculative(self) -> SpeculativeState:
        """What the loaded model's engine reports about speculative decoding.
        Default is "unknown": an adapter without this must never pass as one
        that checked."""
        return SpeculativeState(
            is_active=None,
            detail=f"the {self.config.engine_type.value} adapter does not support it",
        )

    def get_load_metrics(self) -> LoadMetrics:
        """Measurements taken around load_model(): load time, GPU memory,
        peak GPU memory, disk size. Default is "not measurable" (all
        None) -- engines that can genuinely measure these (Transformers)
        override this; vLLM and SGLang intentionally don't,
        since loading happened on a server this process never touched."""
        return LoadMetrics()
