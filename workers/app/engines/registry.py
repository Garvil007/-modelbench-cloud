from __future__ import annotations

from app.engines.base import InferenceEngine
from app.engines.llamacpp_engine import LlamaCppEngine
from app.engines.sglang_engine import SGLangEngine
from app.engines.transformers_engine import TransformersEngine
from app.engines.types import EngineConfig, EngineType
from app.engines.vllm_engine import VLLMEngine

ENGINE_CLASSES: dict[EngineType, type[InferenceEngine]] = {
    EngineType.TRANSFORMERS: TransformersEngine,
    EngineType.VLLM: VLLMEngine,
    EngineType.SGLANG: SGLangEngine,
    EngineType.LLAMACPP: LlamaCppEngine,
}


def create_engine(config: EngineConfig) -> InferenceEngine:
    """Build the adapter instance for the given engine configuration."""
    engine_cls = ENGINE_CLASSES.get(config.engine_type)
    if engine_cls is None:
        raise ValueError(f"Unknown engine type: {config.engine_type}")
    return engine_cls(config)
