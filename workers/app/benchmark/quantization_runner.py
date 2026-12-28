from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.benchmark.metrics import RequestObservation
from app.benchmark.prompts import build_prompt
from app.benchmark.quality_eval import QUALITY_EVAL_SET, QualityEvalOutcome, score_quality
from app.benchmark.runner import WARMUP_REQUESTS, _run_one
from app.engines import EngineConfig, EngineNotAvailableError, GenerationRequest, create_engine
from app.engines.types import LoadMetrics, ResourceUsage


@dataclass
class QuantizationRunResult:
    supported: bool
    skip_reason: str | None
    observations: list[RequestObservation] = field(default_factory=list)
    duration_seconds: float = 0.0
    resource_usage: ResourceUsage = field(default_factory=ResourceUsage)
    load_metrics: LoadMetrics = field(default_factory=LoadMetrics)
    quality: QualityEvalOutcome | None = None


async def _run_quality_eval(adapter, max_output_tokens: int, temperature: float) -> QualityEvalOutcome:
    generations: list[str] = []
    for item in QUALITY_EVAL_SET:
        request = GenerationRequest(
            prompt=item["prompt"],
            max_tokens=min(max_output_tokens, 32),
            temperature=temperature,
        )
        try:
            result = await adapter.generate(request)
            generations.append(result.text)
        except Exception as exc:
            generations.append(f"<error: {exc}>")
    return score_quality(generations)


async def run_quantization_benchmark(
    config: EngineConfig,
    *,
    prompt_dataset: str,
    input_tokens: int,
    max_output_tokens: int,
    temperature: float,
    num_requests: int,
    run_quality_eval: bool,
    warmup_requests: int = WARMUP_REQUESTS,
) -> QuantizationRunResult:
    """Runs one quantization method end-to-end: load the model (measuring
    load time/GPU memory/peak memory/disk size where the engine can
    genuinely report them), run the real streamed benchmark workload at
    concurrency 1 (quantization comparisons measure single-stream
    behavior, not load scaling -- that's what load tests are for), then
    optionally score output quality on a small fixed eval set.

    Never fabricates a result for a configuration this engine/hardware
    can't actually run: an incompatible combination (missing
    bitsandbytes, no CUDA device, unsupported method) is caught and
    returned as `supported=False` with the real reason, so the caller can
    record it and move on to the next method instead of failing the whole
    comparison.
    """
    prompt = build_prompt(prompt_dataset, input_tokens)
    adapter = create_engine(config)

    try:
        await adapter.initialize()
        await adapter.load_model()
    except EngineNotAvailableError as exc:
        return QuantizationRunResult(supported=False, skip_reason=str(exc))

    try:
        for _ in range(warmup_requests):
            await _run_one(adapter, prompt, temperature, max_output_tokens, config.timeout_seconds)

        observations: list[RequestObservation] = []
        wall_start = time.perf_counter()
        for _ in range(num_requests):
            observations.append(
                await _run_one(adapter, prompt, temperature, max_output_tokens, config.timeout_seconds)
            )
        duration_seconds = time.perf_counter() - wall_start

        resource_usage = await adapter.get_resource_usage()
        load_metrics = adapter.get_load_metrics()

        quality = None
        if run_quality_eval:
            quality = await _run_quality_eval(adapter, max_output_tokens, temperature)

        return QuantizationRunResult(
            supported=True,
            skip_reason=None,
            observations=observations,
            duration_seconds=duration_seconds,
            resource_usage=resource_usage,
            load_metrics=load_metrics,
            quality=quality,
        )
    finally:
        await adapter.shutdown()
