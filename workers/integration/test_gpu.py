"""The transformers engine and GPU monitoring on a real NVIDIA GPU. Nothing is
mocked. Needs a GPU, so these tests are not part of the normal suite:

    docker build -f infrastructure/docker/Dockerfile.worker-gpu -t modelbench-worker-gpu .
    docs/testing.md has the `docker run` command that runs this file in that image.

GPU_TEST_MODEL can name another small model with a chat template.
"""

import asyncio
import gc
import os
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

from app.benchmark import aggregate_metrics, run_benchmark  # noqa: E402
from app.benchmark.runner import Workload, run_one  # noqa: E402
from app.engines import (  # noqa: E402
    EngineConfig,
    EngineGenerationError,
    EngineType,
    GenerationRequest,
    create_engine,
)
from app.services.resource_monitor import sample_gpu  # noqa: E402

MODEL = os.environ.get("GPU_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MB = 1024 * 1024
QUESTION = "What is the capital of France? Answer in one word."


def _config(**changes: object) -> EngineConfig:
    options = {
        "engine_type": EngineType.TRANSFORMERS,
        "name": "gpu",
        "model_path": MODEL,
        "device": "cuda",
        **changes,
    }
    return EngineConfig(**options)  # type: ignore[arg-type]


def _allocated_mb() -> float:
    gc.collect()
    return torch.cuda.memory_allocated() / MB


@pytest.fixture
async def engine():
    adapter = create_engine(_config())
    await adapter.initialize()
    await adapter.load_model()
    yield adapter
    await adapter.shutdown()


def test_nvml_reads_the_same_gpu_as_cuda() -> None:
    result = sample_gpu()

    assert result.reason is None
    gpu = result.samples[0]
    assert gpu.name == torch.cuda.get_device_name(0)
    assert gpu.memory_total_mb == pytest.approx(
        torch.cuda.get_device_properties(0).total_memory / MB, rel=0.1
    )
    assert 0 < gpu.temperature_c < 110
    assert 0 <= gpu.utilization_percent <= 100


async def test_nvml_sees_the_model_and_its_work(engine) -> None:
    before = sample_gpu().samples[0]
    stream = asyncio.create_task(
        run_one(engine, Workload("Count from one to two hundred.", 0.0, 200, 120))
    )
    busiest = 0.0
    while not stream.done():
        await asyncio.sleep(0.1)
        busiest = max(busiest, sample_gpu().samples[0].utilization_percent)

    assert (await stream).success
    assert busiest > 10
    assert before.memory_used_mb >= engine.get_load_metrics().gpu_memory_mb * 0.9


async def test_the_model_runs_on_the_gpu_and_leaves_it_empty() -> None:
    empty = _allocated_mb()
    adapter = create_engine(_config())
    await adapter.initialize()
    await adapter.load_model()

    answer = await adapter.generate(
        GenerationRequest(prompt=QUESTION, max_tokens=8, temperature=0.0)
    )
    info, load = adapter.get_model_info(), adapter.get_load_metrics()
    await adapter.shutdown()

    assert "Paris" in answer.text
    assert (info.device, info.dtype) == ("cuda", "float16")
    # Two bytes for each of its parameters.
    assert load.gpu_memory_mb > 500
    assert load.peak_gpu_memory_mb >= load.gpu_memory_mb
    assert load.load_time_seconds > 0
    assert _allocated_mb() - empty < 20


@pytest.mark.parametrize("quantization", ["int8", "int4"])
async def test_quantized_weights_take_less_memory(quantization: str) -> None:
    adapter = create_engine(_config(quantization=quantization))
    await adapter.initialize()
    await adapter.load_model()
    answer = await adapter.generate(
        GenerationRequest(prompt=QUESTION, max_tokens=8, temperature=0.0)
    )
    memory = adapter.get_load_metrics().gpu_memory_mb
    await adapter.shutdown()

    assert answer.text.strip()
    assert memory < 750


async def test_a_streamed_benchmark_measures_real_tokens() -> None:
    observations, duration, usage = await run_benchmark(
        _config(),
        prompt_dataset="general",
        input_tokens=64,
        max_output_tokens=32,
        temperature=0.0,
        num_requests=5,
        concurrency=1,
    )
    metrics = aggregate_metrics(observations, duration)

    assert metrics.successful_requests == 5
    assert all(o.has_measured_tokens for o in observations)
    assert all(0 < o.ttft_ms < o.total_latency_ms for o in observations)
    assert metrics.output_tokens_per_sec == pytest.approx(metrics.output_token_count / duration)
    assert usage.gpu_memory_mb > 500
    assert usage.gpu_name


async def test_out_of_memory_fails_the_request_and_the_engine_recovers(engine) -> None:
    free, _ = torch.cuda.mem_get_info()
    limit = (torch.cuda.memory_allocated() + 8 * MB) / torch.cuda.get_device_properties(
        0
    ).total_memory
    long_prompt = "word " * 6000
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(limit)
    try:
        failed = await run_one(engine, Workload(long_prompt, 0.0, 8, 120))
        with pytest.raises(EngineGenerationError, match="memory"):
            await engine.generate(GenerationRequest(prompt=long_prompt, max_tokens=8))
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)

    assert not failed.success
    assert "OutOfMemoryError" in failed.error
    assert (await run_one(engine, Workload(QUESTION, 0.0, 8, 60))).success
    assert free > 0


async def test_a_model_that_does_not_fit_releases_what_it_took() -> None:
    before = _allocated_mb()
    adapter = create_engine(_config())
    await adapter.initialize()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.05)
    try:
        with pytest.raises(Exception, match="memory"):
            await adapter.load_model()
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
        await adapter.shutdown()

    assert _allocated_mb() - before < 20


async def test_an_interrupted_request_stops_using_the_gpu(engine) -> None:
    async for _ in engine.generate_stream(
        GenerationRequest(prompt="Write a very long story.", max_tokens=2000)
    ):
        break
    await asyncio.sleep(1.0)

    memory = [torch.cuda.memory_allocated()]
    await asyncio.sleep(0.5)
    memory.append(torch.cuda.memory_allocated())
    started = time.perf_counter()
    assert (await run_one(engine, Workload(QUESTION, 0.0, 8, 60))).success

    assert memory[0] == memory[1]
    assert time.perf_counter() - started < 5


def test_a_worker_without_a_visible_gpu_refuses_to_start() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "app.gpu_check"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 1
    assert "CUDA is not available" in result.stderr
