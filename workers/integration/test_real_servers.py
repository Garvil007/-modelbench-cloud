"""The vLLM, SGLang and llama.cpp adapters against real servers. Nothing here is mocked,
so these tests are not part of the normal suite. They need a running server:

    VLLM_URL=http://127.0.0.1:8001/v1 SGLANG_URL=http://127.0.0.1:30000 \\
        python -m pytest integration/test_real_servers.py -rs

Set VLLM_API_KEY, SGLANG_API_KEY or LLAMACPP_API_KEY if the server was started with
--api-key. VLLM_QUANTIZATION=awq and the like set the method; llama.cpp needs one
if it offers several files. docs/testing.md has the commands that start the servers.
"""

import asyncio
import os
from collections.abc import AsyncIterator, Callable

import pytest

from app.benchmark import aggregate_metrics, run_benchmark
from app.benchmark.quantization_runner import run_quantization_benchmark
from app.benchmark.runner import Workload, run_one
from app.engines import (
    EngineConfig,
    EngineError,
    EngineNotAvailableError,
    EngineTimeoutError,
    EngineType,
    GenerationRequest,
    InferenceEngine,
    ModelInfo,
    create_engine,
)

QUESTION = "What is the capital of France? Answer in one word."
SERVERS = {
    EngineType.VLLM: ("VLLM_URL", "VLLM_API_KEY"),
    EngineType.SGLANG: ("SGLANG_URL", "SGLANG_API_KEY"),
    EngineType.LLAMACPP: ("LLAMACPP_URL", "LLAMACPP_API_KEY"),
}

MakeConfig = Callable[..., EngineConfig]


@pytest.fixture(params=list(SERVERS), ids=lambda engine_type: engine_type.value)
def make_config(request: pytest.FixtureRequest) -> MakeConfig:
    url_variable, key_variable = SERVERS[request.param]
    method = os.environ.get(url_variable.replace("_URL", "_QUANTIZATION"))
    url = os.environ.get(url_variable)
    if not url:
        pytest.skip(f"{url_variable} is not set")

    def make(**changes: object) -> EngineConfig:
        options = {
            "engine_type": request.param,
            "name": "real",
            "endpoint_url": url,
            "api_key": os.environ.get(key_variable),
            "timeout_seconds": 60.0,
            "max_retries": 0,
            "quantization": method,
            **changes,
        }
        return EngineConfig(**options)  # type: ignore[arg-type]

    return make


@pytest.fixture
async def start() -> AsyncIterator[Callable]:
    started: list[InferenceEngine] = []

    async def make(config: EngineConfig) -> InferenceEngine:
        engine = create_engine(config)
        await engine.initialize()
        started.append(engine)
        return engine

    yield make
    for engine in started:
        await engine.shutdown()


async def test_reports_the_model_it_serves(make_config: MakeConfig, start: Callable) -> None:
    engine = await start(make_config())

    await engine.load_model()

    assert engine.get_model_info().name not in ("", "real")
    health = await engine.get_health()
    assert health.healthy, health.detail


async def test_refuses_to_stand_in_for_another_model(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config(model_path="nobody/not-served"))

    with pytest.raises(EngineNotAvailableError, match="nobody/not-served"):
        await engine.load_model()


async def test_a_wrong_key_is_named_as_the_problem(
    make_config: MakeConfig, start: Callable
) -> None:
    if not make_config().api_key:
        pytest.skip("the server was started without a key")
    engine = await start(make_config(api_key="wrong"))

    with pytest.raises(EngineError, match="API key"):
        await engine.load_model()


async def test_generates_an_answer_with_token_counts(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config())
    await engine.load_model()

    result = await engine.generate(
        GenerationRequest(prompt=QUESTION, max_tokens=16, temperature=0.0)
    )

    assert result.text.strip()
    assert 0 < result.tokens_generated <= 16
    assert result.finish_reason in ("stop", "length")


async def test_a_streamed_request_is_timed_and_counted(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config())
    await engine.load_model()

    observation = await run_one(
        engine,
        Workload("Write a long story about a sailor.", 0.0, 48, timeout_seconds=60),
    )

    assert observation.success, observation.error
    assert observation.has_measured_tokens
    assert observation.input_tokens > 5
    assert observation.output_tokens == 48
    # Tokens arrive one after another, so the first is there well before the last.
    assert 0 < observation.ttft_ms < observation.total_latency_ms * 0.8


async def test_streamed_and_plain_answers_are_the_same_text(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config())
    await engine.load_model()
    request = GenerationRequest(prompt=QUESTION, max_tokens=16, temperature=0.0)

    plain = await engine.generate(request)
    streamed = "".join([text async for text in engine.generate_stream(request)])

    assert streamed.strip() == plain.text.strip()


async def test_a_timeout_is_reported_as_one(make_config: MakeConfig, start: Callable) -> None:
    patient = await start(make_config())
    await patient.load_model()
    model = patient.get_model_info().name
    engine = await start(make_config(model_path=model, timeout_seconds=0.05))

    with pytest.raises(EngineTimeoutError):
        await engine.generate(GenerationRequest(prompt="Write a long story.", max_tokens=256))


async def test_a_prompt_that_is_too_long_fails_that_request(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config())
    await engine.load_model()

    observation = await run_one(engine, Workload("word " * 200_000, 0.0, 8, timeout_seconds=60))

    assert not observation.success
    assert observation.error


async def test_a_concurrent_benchmark_adds_up(make_config: MakeConfig) -> None:
    models: list[ModelInfo] = []
    observations, duration, _ = await run_benchmark(
        make_config(),
        prompt_dataset="general",
        input_tokens=64,
        max_output_tokens=16,
        temperature=0.0,
        num_requests=12,
        concurrency=4,
        on_ready=models.append,
    )
    metrics = aggregate_metrics(observations, duration)

    assert metrics.successful_requests == 12, observations
    assert metrics.output_token_count == sum(o.output_tokens for o in observations)
    assert metrics.output_tokens_per_sec == pytest.approx(metrics.output_token_count / duration)
    # Four at a time: the whole run takes less than all requests one by one.
    assert duration * 1000 < sum(o.total_latency_ms for o in observations)
    assert models[0].name


async def test_stopping_early_leaves_the_server_usable(
    make_config: MakeConfig, start: Callable
) -> None:
    engine = await start(make_config())
    await engine.load_model()

    async def read_one_token() -> None:
        request = GenerationRequest(prompt="Write a long story.", max_tokens=200)
        async for _ in engine.generate_stream(request):
            return

    await asyncio.gather(*(read_one_token() for _ in range(4)))

    answer = await engine.generate(GenerationRequest(prompt=QUESTION, max_tokens=8))
    assert answer.tokens_generated


async def test_a_wrong_quantization_label_is_refused(
    make_config: MakeConfig, start: Callable
) -> None:
    if make_config().quantization is None:
        pytest.skip("the server's quantization is not set")
    engine = await start(make_config(quantization="bf16"))

    with pytest.raises(EngineNotAvailableError, match="BF16"):
        await engine.load_model()


async def test_a_gguf_comparison_runs_a_different_file_for_each_method(
    make_config: MakeConfig,
) -> None:
    if make_config().engine_type is not EngineType.LLAMACPP:
        pytest.skip("only llama.cpp can change the quantization")
    methods = os.environ.get("LLAMACPP_COMPARE", "q8_0,q4_k_m").split(",")
    results = [
        await run_quantization_benchmark(
            make_config(quantization=method),
            prompt_dataset="general",
            input_tokens=64,
            max_output_tokens=32,
            temperature=0.0,
            num_requests=4,
            run_quality_eval=False,
        )
        for method in methods
    ]

    assert all(result.supported for result in results), results
    sizes = [result.load_metrics.model_size_disk_gb for result in results]
    assert len(set(sizes)) == len(methods), sizes
    assert all(result.load_metrics.load_time_seconds > 0 for result in results[1:])
