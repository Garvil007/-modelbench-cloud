import uuid
from datetime import UTC, datetime

import pytest

from app.schemas.analytics import AnalyticsRun, Insight
from app.services.performance_comparison import comparability_warnings, group_runs
from app.services.performance_insights import (
    RULES,
    concurrency_sweeps,
    config_label,
    generate_insights,
)

MODEL_ID, ENGINE_ID = uuid.uuid4(), uuid.uuid4()


def make_run(**overrides: object) -> AnalyticsRun:
    """A healthy run that triggers no rule."""
    defaults: dict = {
        "id": uuid.uuid4(),
        "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        "source": "benchmark",
        "model_id": MODEL_ID,
        "model": "tiny",
        "engine_id": ENGINE_ID,
        "engine": "local",
        "engine_type": "transformers",
        "quantization": None,
        "hardware": "GPU",
        "workload": "general, 128 in / 128 out tokens",
        "input_tokens": 128,
        "max_output_tokens": 128,
        "concurrency": 1,
        "total_requests": 20,
        "successful_requests": 20,
        "failed_requests": 0,
        "error_rate": 0.0,
        "throughput_tokens_per_sec": 100.0,
        "requests_per_sec": 1.0,
        "latency_avg_ms": 1000.0,
        "latency_p50_ms": 1000.0,
        "latency_p95_ms": 1200.0,
        "ttft_avg_ms": 100.0,
        "ttft_p50_ms": 100.0,
        "ttft_p95_ms": 150.0,
        "time_per_output_token_ms": 10.0,
        "queue_wait_avg_ms": 0.0,
        "queue_wait_p95_ms": 0.0,
        "gpu_memory_mb": 8000.0,
        "gpu_memory_source": "device_samples",
        "gpu_memory_percent": 50.0,
        "gpu_utilization_percent": 70.0,
        "process_memory_mb": 2000.0,
        "quality": [],
    }
    return AnalyticsRun(**{**defaults, **overrides})


def failing(concurrency: int, failed: int, total: int = 20) -> AnalyticsRun:
    return make_run(
        concurrency=concurrency,
        total_requests=total,
        failed_requests=failed,
        successful_requests=total - failed,
        error_rate=failed / total,
    )


def find(runs: list[AnalyticsRun], rule: str) -> list[Insight]:
    return [insight for insight in generate_insights(runs)[0] if insight.rule == rule]


def test_healthy_runs_produce_no_insights_but_report_what_was_checked() -> None:
    insights, checks = generate_insights([make_run()])

    assert insights == []
    status = {check.rule: check.status for check in checks}
    assert status["high_ttft"] == "clear"
    assert status["errors_under_concurrency"] == "not_measured"


def test_missing_measurements_are_reported_as_not_measured() -> None:
    run = make_run(
        gpu_memory_percent=None,
        ttft_p95_ms=None,
        latency_avg_ms=None,
        time_per_output_token_ms=None,
        error_rate=None,
    )

    insights, checks = generate_insights([run])

    assert insights == []
    assert {check.status for check in checks} == {"not_measured"}
    assert len(checks) == len(RULES)


@pytest.mark.parametrize(
    ("percent", "severity"), [(84.9, None), (85.0, "warning"), (95.0, "critical")]
)
def test_high_memory_limits(percent: float, severity: str | None) -> None:
    found = find([make_run(gpu_memory_percent=percent)], "high_memory")
    assert [insight.severity for insight in found] == ([severity] if severity else [])


def test_memory_insight_explains_preallocation_only_for_server_engines() -> None:
    [local] = find([make_run(gpu_memory_percent=90)], "high_memory")
    [remote] = find([make_run(gpu_memory_percent=90, engine_type="vllm")], "high_memory")

    assert local.caveat is None
    assert remote.caveat is not None and "reserve" in remote.caveat


def test_queue_wait_is_judged_against_latency() -> None:
    assert find([make_run(queue_wait_avg_ms=900)], "high_queue_wait") == []

    [insight] = find([make_run(queue_wait_avg_ms=4500, concurrency=2)], "high_queue_wait")

    assert insight.evidence[0].value == "4.5x"
    assert "4.50 s" in insight.explanation


def test_queue_wait_is_one_finding_across_configurations() -> None:
    runs = [make_run(queue_wait_avg_ms=5000, quantization=q) for q in ("int8", "int4")]
    [insight] = find(runs, "high_queue_wait")
    assert insight.subject.endswith("and 1 more")
    assert len(insight.run_ids) == 2


def test_ttft_that_grows_with_concurrency_points_to_queueing() -> None:
    runs = [make_run(ttft_p95_ms=200), make_run(concurrency=16, ttft_p95_ms=2000)]

    [insight] = find(runs, "high_ttft")

    assert "queueing inside the engine" in insight.explanation
    assert insight.recommendations[0].startswith("Queue delays")
    assert insight.run_ids == [runs[1].id]


def test_ttft_that_does_not_grow_points_to_the_prompt() -> None:
    runs = [make_run(ttft_p95_ms=3000), make_run(concurrency=16, ttft_p95_ms=3300)]

    [insight] = find(runs, "high_ttft")

    assert insight.severity == "critical"
    assert "prompt processing rather than" in insight.explanation


def test_moderate_ttft_growth_names_no_cause() -> None:
    runs = [make_run(ttft_p95_ms=800), make_run(concurrency=8, ttft_p95_ms=1500)]
    [insight] = find(runs, "high_ttft")
    assert "points to" not in insight.explanation
    assert insight.evidence[-1].value == "1.9x"


def test_ttft_is_not_compared_across_workloads() -> None:
    runs = [
        make_run(ttft_p95_ms=100, workload="other"),
        make_run(concurrency=16, ttft_p95_ms=2000),
    ]
    [insight] = find(runs, "high_ttft")
    assert "queueing" not in insight.explanation


@pytest.mark.parametrize(
    ("utilization", "advice"),
    [
        (None, "not recorded"),
        (20.0, "limit outside it"),
        (70.0, "does not single out"),
        (97.0, "likely the limit"),
    ],
)
def test_slow_generation_advice_follows_utilization(utilization: float | None, advice: str) -> None:
    run = make_run(time_per_output_token_ms=200, gpu_utilization_percent=utilization)
    [insight] = find([run], "slow_generation")
    assert advice in insight.recommendations[0]
    assert "5.0 tokens per second" in insight.explanation


def test_errors_rising_with_concurrency() -> None:
    runs = [failing(1, 0), failing(8, 1), failing(32, 8)]

    [insight] = find(runs, "errors_under_concurrency")

    assert insight.severity == "critical"
    assert insight.run_ids == [runs[2].id]
    assert "40.0% of requests failed at concurrency 32, up from 0.0%" in insight.explanation
    assert find(runs, "high_error_rate") == []


@pytest.mark.parametrize("runs", [[failing(1, 0), failing(8, 8)], [failing(1, 1, total=4)]])
def test_error_rate_check_is_not_clear_when_a_run_is_over_the_limit(
    runs: list[AnalyticsRun],
) -> None:
    check = next(c for c in generate_insights(runs)[1] if c.rule == "high_error_rate")
    assert check.status == "triggered"
    assert check.detail.endswith("failures: 1.")


def test_single_failure_is_not_enough_evidence() -> None:
    runs = [failing(1, 0, total=10), failing(8, 1, total=10)]
    assert generate_insights(runs)[0] == []


def test_errors_at_every_level_are_not_blamed_on_concurrency() -> None:
    runs = [failing(1, 10), failing(8, 10)]
    assert find(runs, "errors_under_concurrency") == []
    assert len(find(runs, "high_error_rate")) == 1


def test_fully_failed_run_is_reported() -> None:
    [insight] = find([failing(1, 20)], "high_error_rate")
    assert insight.severity == "critical"


def scaling(points: list[tuple[int, float, float]]) -> list[AnalyticsRun]:
    return [
        make_run(concurrency=c, throughput_tokens_per_sec=t, latency_p95_ms=latency)
        for c, t, latency in points
    ]


def test_throughput_saturation_names_the_first_flat_level() -> None:
    runs = scaling([(1, 100, 1000), (4, 380, 1100), (8, 390, 2100), (16, 385, 4000)])
    [insight] = find(runs, "throughput_saturation")
    assert insight.title.endswith("concurrency 4")


def test_a_flat_step_followed_by_growth_is_not_saturation() -> None:
    runs = scaling([(1, 100, 1000), (2, 102, 1500), (4, 300, 1600)])
    assert find(runs, "throughput_saturation") == []


def test_insights_are_ordered_by_severity() -> None:
    runs = [make_run(queue_wait_avg_ms=5000, ttft_p95_ms=1500, gpu_memory_percent=99)]
    severities = [insight.severity for insight in generate_insights(runs)[0]]
    assert severities == ["critical", "warning", "info"]


def test_groups_use_the_median_of_measured_values_only() -> None:
    runs = [
        make_run(quantization="int8", latency_p95_ms=100),
        make_run(quantization="int8", latency_p95_ms=300),
        make_run(quantization="int8", latency_p95_ms=None),
        make_run(latency_p95_ms=None),
    ]

    int8, unspecified = group_runs(runs, "quantization")

    assert (int8.key, int8.run_count) == ("INT8", 3)
    stat = int8.metrics["latency_p95_ms"]
    assert stat is not None
    assert (stat.median, stat.min, stat.max, stat.runs) == (200, 100, 300, 2)
    assert unspecified.key == "Not specified"
    assert unspecified.metrics["latency_p95_ms"] is None


def test_warning_names_other_differences_between_groups() -> None:
    runs = [make_run(engine="a"), make_run(engine="b", concurrency=8, hardware="CPU")]

    [warning] = comparability_warnings(runs, "engine")

    assert "hardware, concurrency" in warning
    assert comparability_warnings([make_run(engine="a"), make_run(engine="b")], "engine") == []


def test_warning_for_standard_and_speculative_runs_in_one_group() -> None:
    runs = [make_run(), make_run(decoding="eagle3, org/draft, 3 tokens")]
    [warning] = comparability_warnings(runs, "engine")
    assert "mix standard and speculative" in warning


def test_warning_for_mixed_memory_instruments() -> None:
    runs = [make_run(), make_run(gpu_memory_source="process_peak")]
    assert any("measured in different ways" in w for w in comparability_warnings(runs, "model"))


def test_speculative_runs_are_never_part_of_a_standard_sweep() -> None:
    first, second = scaling([(1, 100, 500), (8, 101, 2000)])
    assert len(concurrency_sweeps([first, second])) == 1
    speculative = second.model_copy(update={"decoding": "eagle3, org/draft, 3 tokens"})
    assert concurrency_sweeps([first, speculative]) == []
    assert config_label(speculative) == f"{config_label(first)} · eagle3, org/draft, 3 tokens"
