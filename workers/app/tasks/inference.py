import asyncio
import time

from sqlalchemy import text

from app.celery_app import celery_app
from app.core.config import get_worker_settings
from app.db import engine
from app.engines import (
    EngineConfig,
    EngineType,
    GenerationRequest,
    create_engine,
)
from app.engines.policy import check_engine_allowed, resolve_api_key
from app.engines.speculative import SpeculativeConfig
from app.engines.types import EngineError


def _load_engine_row(engine_id: str) -> dict:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM inference_engines WHERE id = :id"), {"id": engine_id})
            .mappings()
            .first()
        )
    if row is None:
        raise ValueError(f"Inference engine {engine_id} not found")
    return dict(row)


DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_RETRIES = 2


def _number(value: int | None, default: int) -> int:
    """Zero is a valid choice, so it must not fall back to the default."""
    return default if value is None else value


def build_engine_config(
    row: dict,
    quantization: str | None = None,
    speculative: SpeculativeConfig | None = None,
) -> EngineConfig:
    """Every job builds its engine here, so this is where the worker refuses a
    model or address it was not configured for."""
    config = EngineConfig(
        engine_type=EngineType(row["engine_type"]),
        name=row["name"],
        model_path=row.get("model_path"),
        endpoint_url=row.get("endpoint_url"),
        api_key=resolve_api_key(row.get("api_key")),
        dtype=row.get("dtype") or "auto",
        device=row.get("device") or "auto",
        timeout_seconds=float(_number(row.get("timeout_seconds"), DEFAULT_TIMEOUT_SECONDS)),
        max_retries=_number(row.get("max_retries"), DEFAULT_MAX_RETRIES),
        quantization=quantization,
        speculative=speculative,
    )
    check_engine_allowed(config, get_worker_settings())
    return config


async def _run_generate(
    config: EngineConfig, prompt: str, temperature: float, max_tokens: int
) -> dict:
    adapter = create_engine(config)
    await adapter.initialize()
    try:
        await adapter.load_model()
        start = time.perf_counter()
        result = await adapter.generate(
            GenerationRequest(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
        )
        wall_ms = (time.perf_counter() - start) * 1000
        model_info = adapter.get_model_info()
        return {
            "text": result.text,
            "tokens_generated": result.tokens_generated,
            "finish_reason": result.finish_reason,
            "generation_time_ms": result.generation_time_ms,
            "wall_time_ms": wall_ms,
            "engine_type": model_info.engine_type.value,
            "model_name": model_info.name,
        }
    finally:
        await adapter.shutdown()


async def _run_health_check(config: EngineConfig) -> dict:
    adapter = create_engine(config)
    await adapter.initialize()
    try:
        status = await adapter.get_health()
        return {"healthy": status.healthy, "detail": status.detail}
    finally:
        await adapter.shutdown()


async def _run_detection(config: EngineConfig) -> dict:
    adapter = create_engine(config)
    try:
        # Transformers would load the whole model here, only to say that it
        # cannot do this.
        if config.engine_type != EngineType.TRANSFORMERS:
            await adapter.initialize()
            await adapter.load_model()
        state = await adapter.detect_speculative()
    except EngineError as exc:
        return {"is_active": None, "detail": str(exc)}
    finally:
        await adapter.shutdown()
    return {
        "is_active": state.is_active,
        "source": state.source,
        "engine_version": state.engine_version,
        "method": state.method,
        "draft_model": state.draft_model,
        "num_speculative_tokens": state.num_speculative_tokens,
        "is_synthetic": state.is_synthetic,
        "has_acceptance_metrics": state.has_acceptance_metrics,
        "detail": state.detail,
    }


@celery_app.task(name="inference.generate", bind=True)
def generate(
    self, engine_id: str, prompt: str, temperature: float = 0.7, max_tokens: int = 256
) -> dict:
    """Runs one real generation request against the configured engine.

    Never fabricates a response: a missing dependency, unreachable endpoint,
    or malformed server reply all surface as a genuine task failure rather
    than a hardcoded "success".
    """
    row = _load_engine_row(engine_id)
    config = build_engine_config(row)
    return asyncio.run(_run_generate(config, prompt, temperature, max_tokens))


@celery_app.task(name="inference.health_check", bind=True)
def health_check(self, engine_id: str) -> dict:
    row = _load_engine_row(engine_id)
    config = build_engine_config(row)
    return asyncio.run(_run_health_check(config))


@celery_app.task(name="inference.detect_speculative", bind=True)
def detect_speculative(self, engine_id: str) -> dict:
    """What the running server says about its speculative decoding."""
    config = build_engine_config(_load_engine_row(engine_id))
    return asyncio.run(_run_detection(config))
