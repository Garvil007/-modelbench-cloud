from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace

from app.benchmark.metrics import RequestObservation
from app.benchmark.prompts import approx_token_count, build_prompt
from app.engines import EngineConfig, EngineError, GenerationRequest, ResourceUsage, create_engine

WARMUP_REQUESTS = 3


async def _run_one(
    adapter, prompt: str, temperature: float, max_output_tokens: int, timeout_seconds: float
) -> RequestObservation:
    """Runs one streamed request, measuring TTFT from the first yielded
    chunk and total latency from request start to stream completion.
    Enforces `timeout_seconds` as a hard ceiling on the whole request, so a
    stalled engine surfaces as a real, reported timeout rather than hanging
    the workload generator forever."""
    start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []

    async def _consume() -> None:
        nonlocal ttft_ms
        request = GenerationRequest(
            prompt=prompt, max_tokens=max_output_tokens, temperature=temperature
        )
        async for chunk in adapter.generate_stream(request):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            chunks.append(chunk)

    try:
        await asyncio.wait_for(_consume(), timeout=timeout_seconds)
        total_latency_ms = (time.perf_counter() - start) * 1000
        output_text = "".join(chunks)
        return RequestObservation(
            success=True,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            input_tokens=approx_token_count(prompt),
            output_tokens=approx_token_count(output_text),
        )
    except (EngineError, TimeoutError, ConnectionError) as exc:
        total_latency_ms = (time.perf_counter() - start) * 1000
        error = (
            "RequestTimeout"
            if isinstance(exc, TimeoutError)
            else f"{type(exc).__name__}: {exc}"[:500]
        )
        return RequestObservation(
            success=False,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            input_tokens=approx_token_count(prompt),
            output_tokens=0,
            error=error,
        )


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
    on_progress: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[list[RequestObservation], float, ResourceUsage]:
    """Runs the full benchmark workflow: initialize the engine once, run
    warm-up requests (discarded), then the measured workload at the
    configured concurrency, using an asyncio.Semaphore to bound how many
    requests are in flight at once (backpressure -- never dispatch more
    than `concurrency` requests to the engine simultaneously). Returns
    measured observations, the wall-clock duration of the measured phase
    only (warm-up excluded), and a best-effort resource-usage snapshot
    (fields the engine can't genuinely report are left None, never guessed).
    """
    prompt = build_prompt(prompt_dataset, input_tokens)
    adapter = create_engine(config)
    await adapter.initialize()
    try:
        await adapter.load_model()

        for _ in range(warmup_requests):
            if should_cancel and should_cancel():
                return [], 0.0, ResourceUsage()
            await _run_one(adapter, prompt, temperature, max_output_tokens, config.timeout_seconds)

        semaphore = asyncio.Semaphore(max(1, concurrency))
        completed = 0
        observations: list[RequestObservation | None] = [None] * num_requests

        async def worker(index: int) -> None:
            nonlocal completed
            dispatched_at = time.perf_counter()
            async with semaphore:
                if should_cancel and should_cancel():
                    return
                queue_wait_ms = (time.perf_counter() - dispatched_at) * 1000
                observation = await _run_one(
                    adapter, prompt, temperature, max_output_tokens, config.timeout_seconds
                )
                observations[index] = replace(observation, queue_wait_ms=queue_wait_ms)
                completed += 1
                if on_progress:
                    on_progress(completed)

        wall_start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(num_requests)))
        duration_seconds = time.perf_counter() - wall_start

        measured = [o for o in observations if o is not None]
        resource_usage = await adapter.get_resource_usage()
        return measured, duration_seconds, resource_usage
    finally:
        await adapter.shutdown()
