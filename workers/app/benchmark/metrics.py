from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestObservation:
    """Timing/outcome of one measured benchmark request.

    `ttft_ms` is None when the request failed before any token was received.
    Warm-up requests are never represented here — the caller excludes them
    before building observations for aggregation.
    """

    success: bool
    ttft_ms: float | None
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    error: str | None = None
    queue_wait_ms: float = 0.0
    # False when the engine did not report token counts and they were estimated.
    has_measured_tokens: bool = False


@dataclass(frozen=True)
class AggregateMetrics:
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    duration_seconds: float
    input_token_count: int
    output_token_count: int
    requests_per_sec: float
    output_tokens_per_sec: float
    total_tokens_per_sec: float
    ttft_avg_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    latency_avg_ms: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    queue_wait_avg_ms: float
    queue_wait_p95_ms: float


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile over already-sorted individual observations: the
    smallest value that at least `fraction` of the observations do not exceed."""
    if not sorted_values:
        return 0.0
    # Rounded first: 0.55 * 100 is 55.00000000000001 in floating point.
    rank = math.ceil(round(len(sorted_values) * fraction, 9))
    return sorted_values[max(rank, 1) - 1]


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_metrics(
    observations: list[RequestObservation], duration_seconds: float
) -> AggregateMetrics:
    """Aggregates per-request observations into the reported metric set.

    `observations` must already exclude warm-up requests. `duration_seconds`
    is the measured wall-clock span of the benchmark phase only (also
    excluding warm-up), used for the two throughput metrics and requests/sec
    so aggregate throughput is never confused with per-request speed.
    """
    total = len(observations)
    successes = [o for o in observations if o.success]
    failed = total - len(successes)
    error_rate = failed / total if total else 0.0

    input_tokens = sum(o.input_tokens for o in successes)
    output_tokens = sum(o.output_tokens for o in successes)

    latencies = sorted(o.total_latency_ms for o in successes)
    ttfts = sorted(o.ttft_ms for o in successes if o.ttft_ms is not None)
    # Queue wait happens before a request even reaches the engine, so it is
    # measured over every attempted request, successes and failures alike.
    queue_waits = sorted(o.queue_wait_ms for o in observations)

    safe_duration = duration_seconds if duration_seconds > 0 else 0.0
    requests_per_sec = len(successes) / safe_duration if safe_duration > 0 else 0.0
    output_tokens_per_sec = output_tokens / safe_duration if safe_duration > 0 else 0.0
    total_tokens_per_sec = (
        (input_tokens + output_tokens) / safe_duration if safe_duration > 0 else 0.0
    )

    return AggregateMetrics(
        total_requests=total,
        successful_requests=len(successes),
        failed_requests=failed,
        error_rate=error_rate,
        duration_seconds=safe_duration,
        input_token_count=input_tokens,
        output_token_count=output_tokens,
        requests_per_sec=requests_per_sec,
        output_tokens_per_sec=output_tokens_per_sec,
        total_tokens_per_sec=total_tokens_per_sec,
        ttft_avg_ms=_average(ttfts),
        ttft_p50_ms=_percentile(ttfts, 0.50),
        ttft_p90_ms=_percentile(ttfts, 0.90),
        ttft_p95_ms=_percentile(ttfts, 0.95),
        ttft_p99_ms=_percentile(ttfts, 0.99),
        latency_avg_ms=_average(latencies),
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p90_ms=_percentile(latencies, 0.90),
        latency_p95_ms=_percentile(latencies, 0.95),
        latency_p99_ms=_percentile(latencies, 0.99),
        queue_wait_avg_ms=_average(queue_waits),
        queue_wait_p95_ms=_percentile(queue_waits, 0.95),
    )
