import pytest

from app.benchmark.metrics import RequestObservation, _percentile, aggregate_metrics


def _obs(
    *,
    success: bool = True,
    ttft_ms: float | None = 10.0,
    total_latency_ms: float = 100.0,
    input_tokens: int = 50,
    output_tokens: int = 20,
    error: str | None = None,
    queue_wait_ms: float = 0.0,
) -> RequestObservation:
    return RequestObservation(
        success=success,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        error=error,
        queue_wait_ms=queue_wait_ms,
    )


def test_counts_and_error_rate_with_mixed_outcomes() -> None:
    observations = [
        _obs(success=True),
        _obs(success=True),
        _obs(success=False, ttft_ms=None, total_latency_ms=5.0, output_tokens=0, error="boom"),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=2.0)

    assert metrics.total_requests == 3
    assert metrics.successful_requests == 2
    assert metrics.failed_requests == 1
    assert metrics.error_rate == 1 / 3


def test_token_counts_only_include_successful_requests() -> None:
    observations = [
        _obs(success=True, input_tokens=100, output_tokens=40),
        _obs(success=False, ttft_ms=None, input_tokens=100, output_tokens=0, error="timeout"),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=1.0)

    assert metrics.input_token_count == 100
    assert metrics.output_token_count == 40


def test_throughput_metrics_divide_by_measured_duration() -> None:
    observations = [
        _obs(input_tokens=50, output_tokens=20),
        _obs(input_tokens=50, output_tokens=20),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=4.0)

    assert metrics.requests_per_sec == 2 / 4.0
    assert metrics.output_tokens_per_sec == 40 / 4.0
    assert metrics.total_tokens_per_sec == 140 / 4.0


def test_throughput_metrics_are_zero_for_zero_duration() -> None:
    observations = [_obs()]

    metrics = aggregate_metrics(observations, duration_seconds=0.0)

    assert metrics.requests_per_sec == 0.0
    assert metrics.output_tokens_per_sec == 0.0
    assert metrics.total_tokens_per_sec == 0.0


def test_latency_percentiles_match_nearest_rank_over_ten_samples() -> None:
    # Ten successful requests with latencies 10, 20, ..., 100 ms.
    observations = [_obs(total_latency_ms=float(ms)) for ms in range(10, 101, 10)]

    metrics = aggregate_metrics(observations, duration_seconds=1.0)

    assert metrics.latency_avg_ms == 55.0
    assert metrics.latency_p50_ms == 50.0
    assert metrics.latency_p90_ms == 90.0
    assert metrics.latency_p95_ms == 100.0
    assert metrics.latency_p99_ms == 100.0


@pytest.mark.parametrize(
    ("count", "fraction", "expected"),
    [(1, 0.5, 1), (4, 0.5, 2), (5, 0.5, 3), (20, 0.95, 19), (100, 0.55, 55), (100, 0.99, 99)],
)
def test_percentile_is_the_smallest_value_covering_the_fraction(count, fraction, expected):
    assert _percentile([float(n) for n in range(1, count + 1)], fraction) == expected


def test_ttft_metrics_exclude_failed_and_ttft_less_requests() -> None:
    observations = [
        _obs(ttft_ms=5.0),
        _obs(ttft_ms=15.0),
        _obs(success=False, ttft_ms=None, total_latency_ms=1.0, output_tokens=0, error="x"),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=1.0)

    assert metrics.ttft_avg_ms == 10.0
    assert metrics.ttft_p50_ms == 5.0


def test_empty_observations_report_zeroed_metrics_not_fabricated_values() -> None:
    metrics = aggregate_metrics([], duration_seconds=0.0)

    assert metrics.total_requests == 0
    assert metrics.error_rate == 0.0
    assert metrics.latency_avg_ms == 0.0
    assert metrics.ttft_avg_ms == 0.0
    assert metrics.requests_per_sec == 0.0


def test_all_requests_failed_yields_full_error_rate_and_zero_token_counts() -> None:
    observations = [
        _obs(success=False, ttft_ms=None, total_latency_ms=1.0, output_tokens=0, error="a"),
        _obs(success=False, ttft_ms=None, total_latency_ms=1.0, output_tokens=0, error="b"),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=1.0)

    assert metrics.error_rate == 1.0
    assert metrics.successful_requests == 0
    assert metrics.input_token_count == 0
    assert metrics.output_token_count == 0


def test_queue_wait_metrics_include_failed_requests() -> None:
    # Queue wait happens before dispatch, so it's measured regardless of
    # whether the request itself later succeeded or failed.
    observations = [
        _obs(queue_wait_ms=0.0),
        _obs(queue_wait_ms=10.0),
        _obs(success=False, ttft_ms=None, output_tokens=0, error="x", queue_wait_ms=20.0),
    ]

    metrics = aggregate_metrics(observations, duration_seconds=1.0)

    assert metrics.queue_wait_avg_ms == 10.0
    assert metrics.queue_wait_p95_ms == 20.0
