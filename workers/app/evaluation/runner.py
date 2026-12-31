from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict

from app.engines import EngineConfig, EngineType, GenerationRequest, create_engine
from app.engines.base import InferenceEngine
from app.engines.types import ResourceUsage
from app.evaluation.judge import JUDGE_PROMPT_VERSION, JudgeVerdict, judge_response
from app.evaluation.types import EvalExample, EvalSettings, GeneratedResponse

logger = logging.getLogger("app.evaluations")

# Discarded, so one-off setup cost isn't charged to the first example's latency.
WARMUP_PROMPT = "Hello"
WARMUP_MAX_TOKENS = 1


def describe_engine(adapter: InferenceEngine, config: EngineConfig) -> dict:
    """What actually served the run, as opposed to what was requested."""
    info = adapter.get_model_info()
    return {
        "engine_name": config.name,
        "engine_type": info.engine_type.value,
        "served_model": info.name,
        "device": info.device,
        "dtype": info.dtype,
        "prompt_format": "chat_template" if adapter.applies_chat_template else "raw_text",
        "seed_applied": adapter.supports_seed,
        # Remote servers were quantized (or not) at startup; there it's a label.
        "quantization_applied": bool(config.quantization)
        and config.engine_type is EngineType.TRANSFORMERS,
        "load_metrics": asdict(adapter.get_load_metrics()),
    }


def _finish_reason(raw: object) -> str | None:
    """SGLang reports {"type": "length", ...}; the others report a string."""
    value = raw.get("type") if isinstance(raw, dict) else raw
    return str(value) if value else None


async def _generate_one(
    adapter: InferenceEngine, example: EvalExample, settings: EvalSettings
) -> GeneratedResponse:
    def request(sample_index: int) -> GenerationRequest:
        return GenerationRequest(
            prompt=example.prompt,
            max_tokens=settings.max_output_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            # Distinct per sample; repeating one seed would make consistency trivial.
            seed=settings.seed + sample_index,
        )

    try:
        primary = await adapter.generate(request(0))
    except Exception as exc:
        # One bad example must not discard the rest of the run.
        return GeneratedResponse(
            example_id=example.id,
            position=example.position,
            text=None,
            error=f"{type(exc).__name__}: {exc}"[:1000],
        )

    extra_samples: list[str] = []
    for index in range(1, settings.consistency_samples):
        try:
            extra_samples.append((await adapter.generate(request(index))).text or "")
        except Exception:
            # Repeats only feed consistency; the measured response still stands.
            logger.warning("Repeat sample %d failed for example %s", index, example.id)
    return GeneratedResponse(
        example_id=example.id,
        position=example.position,
        text=primary.text or "",
        latency_ms=primary.generation_time_ms,
        tokens_generated=primary.tokens_generated,
        finish_reason=_finish_reason(primary.finish_reason),
        extra_samples=extra_samples,
    )


async def generate_responses(
    config: EngineConfig,
    examples: list[EvalExample],
    settings: EvalSettings,
    *,
    on_ready: Callable[[dict], None] | None = None,
    on_response: Callable[[GeneratedResponse], None],
    should_cancel: Callable[[], bool],
) -> tuple[dict, ResourceUsage]:
    """Runs every example in dataset order, one request at a time, so latency
    reflects the engine rather than queueing. Hands each response to
    `on_response` immediately so finished work survives a later failure.
    `on_ready` is told what is about to serve the run and may raise to stop it."""
    adapter = create_engine(config)
    try:
        await adapter.initialize()
        await adapter.load_model()
        if on_ready:
            on_ready(describe_engine(adapter, config))
        if examples:
            await adapter.generate(
                GenerationRequest(
                    prompt=WARMUP_PROMPT, max_tokens=WARMUP_MAX_TOKENS, temperature=0.0
                )
            )
        for example in examples:
            if should_cancel():
                break
            on_response(await _generate_one(adapter, example, settings))
        return describe_engine(adapter, config), await adapter.get_resource_usage()
    finally:
        await adapter.shutdown()


async def judge_responses(
    config: EngineConfig,
    items: list[tuple[EvalExample, str]],
    *,
    on_verdict: Callable[[str, JudgeVerdict], None],
    should_cancel: Callable[[], bool],
) -> dict:
    adapter = create_engine(config)
    try:
        await adapter.initialize()
        await adapter.load_model()
        for example, response in items:
            if should_cancel():
                break
            on_verdict(example.id, await judge_response(adapter, example, response))
        return {
            "status": "ok",
            "engine_name": config.name,
            "served_model": adapter.get_model_info().name,
            "prompt_version": JUDGE_PROMPT_VERSION,
        }
    finally:
        await adapter.shutdown()
