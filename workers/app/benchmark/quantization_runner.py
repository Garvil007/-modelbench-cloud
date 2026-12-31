from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from app.benchmark.metrics import RequestObservation
from app.benchmark.prompts import build_prompt
from app.benchmark.quality_eval import QUALITY_EVAL_SET, QualityEvalOutcome, score_quality
from app.benchmark.runner import WARMUP_REQUESTS, Workload, measure_workload
from app.engines import (
    EngineConfig,
    EngineNotAvailableError,
    GenerationRequest,
    InferenceEngine,
    create_engine,
)
from app.engines.types import LoadMetrics, ModelInfo, ResourceUsage

logger = logging.getLogger("app.benchmark")

QUALITY_MAX_TOKENS = 32


@dataclass
class QuantizationRunResult:
    supported: bool
    skip_reason: str | None
    observations: list[RequestObservation] = field(default_factory=list)
    duration_seconds: float = 0.0
    resource_usage: ResourceUsage = field(default_factory=ResourceUsage)
    load_metrics: LoadMetrics = field(default_factory=LoadMetrics)
    quality: QualityEvalOutcome | None = None
    model: ModelInfo | None = None


async def _run_quality_eval(adapter: InferenceEngine) -> QualityEvalOutcome:
    """Greedy decoding, so that methods differ by their weights and not by the
    luck of sampling."""
    generations: list[str | None] = []
    for item in QUALITY_EVAL_SET:
        request = GenerationRequest(
            prompt=item["prompt"], max_tokens=QUALITY_MAX_TOKENS, temperature=0.0
        )
        try:
            generations.append((await adapter.generate(request)).text)
        except Exception:
            # Not the error text: it could contain the expected answer.
            logger.warning("A quality prompt failed", exc_info=True)
            generations.append(None)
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
    should_cancel: Callable[[], bool] | None = None,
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
    workload = Workload(
        prompt=build_prompt(prompt_dataset, input_tokens),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout_seconds=config.timeout_seconds,
    )
    adapter: InferenceEngine | None = None
    try:
        try:
            adapter = create_engine(config)
            await adapter.initialize()
            await adapter.load_model()
        except EngineNotAvailableError as exc:
            return QuantizationRunResult(supported=False, skip_reason=str(exc))

        observations, duration_seconds = await measure_workload(
            adapter,
            workload,
            num_requests=num_requests,
            concurrency=1,
            warmup_requests=warmup_requests,
            should_cancel=should_cancel,
        )
        resource_usage = await adapter.get_resource_usage()
        load_metrics = adapter.get_load_metrics()
        is_finished = len(observations) == num_requests
        quality = await _run_quality_eval(adapter) if run_quality_eval and is_finished else None

        return QuantizationRunResult(
            supported=True,
            skip_reason=None,
            # Requests are sent one after another on purpose, so none of them queues.
            observations=[replace(o, queue_wait_ms=0.0) for o in observations],
            duration_seconds=duration_seconds,
            resource_usage=resource_usage,
            load_metrics=load_metrics,
            quality=quality,
            model=adapter.get_model_info(),
        )
    finally:
        if adapter is not None:
            await adapter.shutdown()
