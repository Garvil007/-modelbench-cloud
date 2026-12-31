"""The quantization runner against a fake engine that needs no model."""

import pytest

from app.benchmark import quantization_runner, runner
from app.benchmark.quality_eval import QUALITY_EVAL_SET, score_quality
from app.engines import EngineConfig, EngineGenerationError, EngineNotAvailableError, EngineType
from app.engines.types import GenerationResult, LoadMetrics, ModelInfo, ResourceUsage

CONFIG = EngineConfig(engine_type=EngineType.TRANSFORMERS, name="fake", model_path="fake")
ANSWERS = ["Paris", "19", "blue", "H2O", "seven"]


class _FakeEngine:
    def __init__(self, load_error=None, generate_error=None):
        self.load_error = load_error
        self.generate_error = generate_error
        self.is_shut_down = False
        self.temperatures: list[float] = []

    async def initialize(self):
        pass

    async def load_model(self):
        if self.load_error:
            raise self.load_error

    async def generate_stream(self, request):
        yield "some words"

    async def generate(self, request):
        self.temperatures.append(request.temperature)
        if self.generate_error:
            raise self.generate_error
        prompts = [item["prompt"] for item in QUALITY_EVAL_SET]
        return GenerationResult(ANSWERS[prompts.index(request.prompt)], 1, "stop", 1.0)

    def get_model_info(self):
        return ModelInfo(name="fake", engine_type=EngineType.TRANSFORMERS)

    async def get_resource_usage(self):
        return ResourceUsage()

    def get_load_metrics(self):
        return LoadMetrics(load_time_seconds=1.0)

    async def shutdown(self):
        self.is_shut_down = True


async def _run(monkeypatch, engine, **overrides):
    monkeypatch.setattr(quantization_runner, "create_engine", lambda _config: engine)
    options = {
        "prompt_dataset": "general",
        "input_tokens": 8,
        "max_output_tokens": 8,
        "temperature": 0.7,
        "num_requests": 3,
        "run_quality_eval": True,
        "warmup_requests": 0,
        **overrides,
    }
    return await quantization_runner.run_quantization_benchmark(CONFIG, **options)


async def test_measures_requests_and_scores_quality_with_greedy_decoding(monkeypatch):
    engine = _FakeEngine()
    result = await _run(monkeypatch, engine)

    assert len(result.observations) == 3
    assert {o.queue_wait_ms for o in result.observations} == {0.0}
    assert result.quality is not None and result.quality.score == 1.0
    assert set(engine.temperatures) == {0.0}
    assert engine.is_shut_down


async def test_an_unsupported_method_is_reported_and_releases_the_engine(monkeypatch):
    engine = _FakeEngine(load_error=EngineNotAvailableError("needs CUDA"))
    result = await _run(monkeypatch, engine)

    assert (result.supported, result.skip_reason) == (False, "needs CUDA")
    assert engine.is_shut_down


async def test_a_crash_while_loading_releases_the_engine(monkeypatch):
    engine = _FakeEngine(load_error=RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError):
        await _run(monkeypatch, engine)
    assert engine.is_shut_down


async def test_failed_generations_never_score(monkeypatch):
    error = EngineGenerationError("paris 19 blue h2o 7")
    result = await _run(monkeypatch, _FakeEngine(generate_error=error))

    assert result.quality is not None
    assert result.quality.score == 0.0
    assert result.quality.per_prompt[0]["answer"] is None


async def test_a_cancelled_run_stops_before_the_quality_check(monkeypatch):
    engine = _FakeEngine()
    result = await _run(monkeypatch, engine, warmup_requests=1, should_cancel=lambda: True)

    assert result.observations == []
    assert result.quality is None


def test_quality_matches_whole_words_only():
    assert score_quality(["Paris.", "It is 19", "BLUE!", "h2o", "7"]).score == 1.0
    assert score_quality(["Parisian", "190", "bluebird", "h2o2", "17"]).score == 0.0


async def test_requests_are_not_delayed_by_status_updates(monkeypatch):
    """A slow database must not show up in the measured timings."""
    import time

    result, duration = await runner.measure_workload(
        _FakeEngine(),
        runner.Workload("hi", 0.0, 8, 5.0),
        num_requests=20,
        concurrency=1,
        warmup_requests=0,
        on_progress=lambda _n: time.sleep(0.3),
    )

    assert len(result) == 20
    assert duration < 0.2


async def test_a_failing_status_update_does_not_end_the_run():
    def fail(_completed):
        raise ConnectionError("database gone")

    result, _duration = await runner.measure_workload(
        _FakeEngine(),
        runner.Workload("hi", 0.0, 8, 5.0),
        num_requests=2,
        concurrency=1,
        warmup_requests=0,
        on_progress=fail,
    )
    assert len(result) == 2
