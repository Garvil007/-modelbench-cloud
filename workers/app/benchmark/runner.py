from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace

from app.benchmark.metrics import RequestObservation
from app.benchmark.prompts import approx_token_count, build_prompt
from app.engines import (
    EngineConfig,
    EngineError,
    GenerationRequest,
    InferenceEngine,
    ModelInfo,
    ResourceUsage,
    TokenUsage,
    create_engine,
)
from app.engines.speculative import CONFIGURATION_KEY, verify

logger = logging.getLogger("app.benchmark")

WARMUP_REQUESTS = 3
STATUS_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True)
class Workload:
    prompt: str
    temperature: float
    max_output_tokens: int
    timeout_seconds: float


async def run_one(adapter: InferenceEngine, workload: Workload) -> RequestObservation:
    """Runs one streamed request, measuring TTFT from the first yielded
    chunk and total latency from request start to stream completion.
    Enforces the timeout as a hard ceiling on the whole request, so a
    stalled engine surfaces as a real, reported timeout rather than hanging
    the workload generator forever."""
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage: list[TokenUsage] = []
    request = GenerationRequest(
        prompt=workload.prompt,
        max_tokens=workload.max_output_tokens,
        temperature=workload.temperature,
        on_usage=usage.append,
    )
    start = time.perf_counter()

    async def _consume() -> None:
        nonlocal ttft_ms
        async for chunk in adapter.generate_stream(request):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            chunks.append(chunk)

    error: str | None = None
    try:
        await asyncio.wait_for(_consume(), timeout=workload.timeout_seconds)
    except TimeoutError:
        error = "RequestTimeout"
    except (EngineError, ConnectionError) as exc:
        error = f"{type(exc).__name__}: {exc}"[:500]
    total_latency_ms = (time.perf_counter() - start) * 1000

    if error is None and usage:
        input_tokens, output_tokens = usage[-1].input_tokens, usage[-1].output_tokens
    else:
        input_tokens = approx_token_count(workload.prompt)
        output_tokens = approx_token_count("".join(chunks)) if error is None else 0
    return RequestObservation(
        success=error is None,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        error=error,
        has_measured_tokens=error is None and bool(usage),
    )


@asynccontextmanager
async def _status_updates(
    count_completed: Callable[[], int],
    cancelled: asyncio.Event,
    on_progress: Callable[[int], None] | None,
    should_cancel: Callable[[], bool] | None,
) -> AsyncIterator[None]:
    """Reports progress and watches for cancellation while requests run. Both
    are database calls, so they happen in a thread and at a fixed interval:
    inside the request loop they would delay the requests being timed."""

    async def _update() -> None:
        try:
            if on_progress:
                await asyncio.to_thread(on_progress, count_completed())
            if should_cancel and await asyncio.to_thread(should_cancel):
                cancelled.set()
        except Exception:
            logger.exception("Could not update the job status; the benchmark goes on")

    async def _loop() -> None:
        while not cancelled.is_set():
            await _update()
            await asyncio.sleep(STATUS_INTERVAL_SECONDS)

    task = asyncio.create_task(_loop())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await _update()


async def measure_workload(
    adapter: InferenceEngine,
    workload: Workload,
    *,
    num_requests: int,
    concurrency: int,
    warmup_requests: int = WARMUP_REQUESTS,
    on_progress: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[RequestObservation], float]:
    """Runs warm-up requests (discarded), then the measured requests with at
    most `concurrency` in flight. Returns the observations in request order and
    the wall-clock duration of the measured phase only. After a cancellation,
    requests in flight finish and the rest are never sent."""
    for _ in range(warmup_requests):
        if should_cancel and await asyncio.to_thread(should_cancel):
            return [], 0.0
        await run_one(adapter, workload)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    cancelled = asyncio.Event()
    observations: dict[int, RequestObservation] = {}

    async def send(index: int) -> None:
        dispatched_at = time.perf_counter()
        async with semaphore:
            if cancelled.is_set():
                return
            queue_wait_ms = (time.perf_counter() - dispatched_at) * 1000
            observation = await run_one(adapter, workload)
            observations[index] = replace(observation, queue_wait_ms=queue_wait_ms)

    async with _status_updates(lambda: len(observations), cancelled, on_progress, should_cancel):
        wall_start = time.perf_counter()
        await asyncio.gather(*(send(i) for i in range(num_requests)))
        duration_seconds = time.perf_counter() - wall_start

    return [observations[i] for i in sorted(observations)], duration_seconds


async def _describe_model(adapter: InferenceEngine, config: EngineConfig) -> ModelInfo:
    """Before anything is measured: a server without the expected speculative
    decoding raises here, so its numbers are never saved under that name."""
    model = adapter.get_model_info()
    if config.speculative is None:
        return model
    found = await adapter.detect_speculative()
    label = getattr(adapter, "label", config.engine_type.value)
    verified = verify(config.speculative, found, label)
    return replace(model, extra={**model.extra, CONFIGURATION_KEY: verified})


async def run_benchmark(
    config: EngineConfig,
    *,
    prompt_dataset: str,
    input_tokens: int,
    max_output_tokens: int,
    temperature: float,
    num_requests: int,
    concurrency: int,
    warmup_requests: int = WARMUP_REQUESTS,
    on_ready: Callable[[ModelInfo], None] | None = None,
    on_progress: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[RequestObservation], float, ResourceUsage]:
    """Loads the engine once, measures the workload and takes a best-effort
    resource snapshot (fields the engine can't genuinely report are left None,
    never guessed). `on_ready` is told which model is really being measured."""
    workload = Workload(
        prompt=build_prompt(prompt_dataset, input_tokens),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout_seconds=config.timeout_seconds,
    )
    adapter = create_engine(config)
    try:
        await adapter.initialize()
        await adapter.load_model()
        model = await _describe_model(adapter, config)
        if on_ready:
            on_ready(model)
        observations, duration_seconds = await measure_workload(
            adapter,
            workload,
            num_requests=num_requests,
            concurrency=concurrency,
            warmup_requests=warmup_requests,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )
        if not observations:
            return [], 0.0, ResourceUsage()
        return observations, duration_seconds, await adapter.get_resource_usage()
    finally:
        await adapter.shutdown()
