from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from app.benchmark.metrics import RequestObservation
from app.benchmark.prompts import approx_token_count, build_prompt
from app.engines import EngineConfig, EngineError, GenerationRequest, create_engine

WARMUP_REQUESTS = 3


async def _run_one(
    adapter, prompt: str, temperature: float, max_output_tokens: int
) -> RequestObservation:
    """Runs one streamed request, measuring TTFT from the first yielded
    chunk and total latency from request start to stream completion."""
    start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    try:
        request = GenerationRequest(
            prompt=prompt, max_tokens=max_output_tokens, temperature=temperature
        )
        async for chunk in adapter.generate_stream(request):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            chunks.append(chunk)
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
        return RequestObservation(
            success=False,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
            input_tokens=approx_token_count(prompt),
            output_tokens=0,
            error=f"{type(exc).__name__}: {exc}"[:500],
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
) -> tuple[list[RequestObservation], float]:
    """Runs the full benchmark workflow: initialize the engine once, run
    warm-up requests (discarded), then the measured workload at the
    configured concurrency. Returns measured observations plus the
    wall-clock duration of the measured phase only (warm-up excluded).
    """
    prompt = build_prompt(prompt_dataset, input_tokens)
    adapter = create_engine(config)
    await adapter.initialize()
    try:
        await adapter.load_model()

        for _ in range(warmup_requests):
            if should_cancel and should_cancel():
                return [], 0.0
            await _run_one(adapter, prompt, temperature, max_output_tokens)

        semaphore = asyncio.Semaphore(max(1, concurrency))
        completed = 0
        observations: list[RequestObservation | None] = [None] * num_requests

        async def worker(index: int) -> None:
            nonlocal completed
            async with semaphore:
                if should_cancel and should_cancel():
                    return
                observations[index] = await _run_one(
                    adapter, prompt, temperature, max_output_tokens
                )
                completed += 1
                if on_progress:
                    on_progress(completed)

        wall_start = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(num_requests)))
        duration_seconds = time.perf_counter() - wall_start

        measured = [o for o in observations if o is not None]
        return measured, duration_seconds
    finally:
        await adapter.shutdown()
