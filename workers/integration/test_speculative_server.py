"""Speculative decoding against a real vLLM server with a real draft model. Nothing
here is mocked, so these tests are not part of the normal suite. They need a server:

    VLLM_URL=http://127.0.0.1:8001/v1 VLLM_DRAFT_MODEL=Qwen/Qwen2.5-0.5B \\
        python -m pytest integration/test_speculative_server.py -rs

VLLM_DRAFT_TOKENS (3) and VLLM_DRAFT_METHOD (draft_model) describe the server too. Leave
VLLM_DRAFT_MODEL empty for a server without speculative decoding, which must be refused.
docs/testing.md has the commands that start the servers.
"""

import os
from dataclasses import replace

import pytest

from app.benchmark import aggregate_metrics, run_benchmark
from app.engines import (
    EngineConfig,
    EngineNotAvailableError,
    EngineType,
    ModelInfo,
    create_engine,
)
from app.engines.speculative import CONFIGURATION_KEY, SpeculativeConfig, SpeculativeState

URL = os.environ.get("VLLM_URL")
DRAFT_MODEL = os.environ.get("VLLM_DRAFT_MODEL")
METHOD = os.environ.get("VLLM_DRAFT_METHOD", "draft_model")
TOKENS = int(os.environ.get("VLLM_DRAFT_TOKENS", "3"))
NUM_REQUESTS = 4

pytestmark = pytest.mark.skipif(not URL, reason="VLLM_URL is not set")
needs_draft = pytest.mark.skipif(not DRAFT_MODEL, reason="VLLM_DRAFT_MODEL is not set")


def make_config(**changes: object) -> EngineConfig:
    options = {
        "engine_type": EngineType.VLLM,
        "name": "real",
        "endpoint_url": URL,
        "api_key": os.environ.get("VLLM_API_KEY"),
        "timeout_seconds": 120.0,
        "max_retries": 0,
        **changes,
    }
    return EngineConfig(**options)  # type: ignore[arg-type]


async def ask_server() -> tuple[str, SpeculativeState]:
    """The name of the served model and what the server says it runs."""
    engine = create_engine(make_config())
    await engine.initialize()
    try:
        await engine.load_model()
        return engine.get_model_info().name, await engine.detect_speculative()
    finally:
        await engine.shutdown()


async def describe_server() -> SpeculativeConfig:
    target, _ = await ask_server()
    return SpeculativeConfig(
        method=METHOD,
        target_model=target,
        draft_model=DRAFT_MODEL or "nobody/draft",
        num_speculative_tokens=TOKENS,
    )


async def benchmark(speculative: SpeculativeConfig) -> tuple[ModelInfo, list, float]:
    models: list[ModelInfo] = []
    observations, duration, _ = await run_benchmark(
        make_config(speculative=speculative),
        prompt_dataset="general",
        input_tokens=64,
        max_output_tokens=24,
        temperature=0.0,
        num_requests=NUM_REQUESTS,
        concurrency=2,
        on_ready=models.append,
    )
    return models[0], observations, duration


@needs_draft
async def test_the_server_reveals_its_draft_tokens_and_version() -> None:
    _, found = await ask_server()

    assert found.is_active is True
    assert found.num_speculative_tokens == TOKENS
    assert found.engine_version
    assert found.has_acceptance_metrics


@needs_draft
async def test_a_matching_server_is_measured_and_the_proof_is_kept() -> None:
    wanted = await describe_server()

    model, observations, duration = await benchmark(wanted)

    metrics = aggregate_metrics(observations, duration)
    assert metrics.successful_requests == NUM_REQUESTS, observations
    # Several tokens can arrive in one chunk, so only the server's count is right.
    assert all(o.has_measured_tokens and 0 < o.output_tokens <= 24 for o in observations)
    proof = model.extra[CONFIGURATION_KEY]
    assert {"target_model", "num_speculative_tokens"} <= set(proof["verified"])
    if proof["source"] == "/server_info":
        assert proof["unconfirmed"] == []
        assert proof["is_synthetic"] is False
    else:
        assert proof["unconfirmed"] == ["method", "draft_model"]


@needs_draft
async def test_another_number_of_draft_tokens_is_refused() -> None:
    wanted = replace(await describe_server(), num_speculative_tokens=TOKENS + 1)

    with pytest.raises(EngineNotAvailableError, match=f"num_speculative_tokens is {TOKENS}"):
        await benchmark(wanted)


@needs_draft
@pytest.mark.parametrize("change", [{"method": "eagle3"}, {"draft_model": "nobody/draft"}])
async def test_another_method_or_draft_is_refused_if_the_server_reveals_them(
    change: dict[str, str],
) -> None:
    _, found = await ask_server()
    if found.source != "/server_info":
        pytest.skip("the server does not run in development mode")
    wanted = replace(await describe_server(), **change)

    with pytest.raises(EngineNotAvailableError, match=f"{next(iter(change))} is "):
        await benchmark(wanted)


@pytest.mark.skipif(bool(DRAFT_MODEL), reason="the server runs speculative decoding")
async def test_a_server_without_speculative_decoding_is_refused() -> None:
    with pytest.raises(EngineNotAvailableError, match="runs without speculative decoding"):
        await benchmark(await describe_server())
