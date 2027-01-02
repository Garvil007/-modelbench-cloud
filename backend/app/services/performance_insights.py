"""Rule-based optimization insights.

Each rule compares measured values with a fixed limit and says which values
triggered it. Limits are rules of thumb for interactive use, not standards;
they are shown to the user with every finding.
"""

import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median

from app.models.enums import LOCALLY_MEASURABLE_LOAD_METRICS
from app.schemas.analytics import (
    STANDARD_DECODING,
    AnalyticsRun,
    Insight,
    InsightCheck,
    InsightEvidence,
)

MEMORY_WARNING_PERCENT = 85.0
MEMORY_CRITICAL_PERCENT = 95.0
QUEUE_TO_LATENCY_RATIO = 1.0
MIN_QUEUE_WAIT_MS = 100.0
TTFT_WARNING_MS = 1000.0
TTFT_CRITICAL_MS = 3000.0
TTFT_GROWTH_RATIO = 2.0
TTFT_SIMILAR_RATIO = 1.25
SLOW_TOKEN_MS = 100.0
LOW_GPU_UTILIZATION_PERCENT = 50.0
HIGH_GPU_UTILIZATION_PERCENT = 90.0
ERROR_RATE_LIMIT = 0.05
ERROR_RATE_CRITICAL = 0.25
# One failure in a short run is a large percentage but weak evidence.
MIN_FAILED_REQUESTS = 2
SATURATION_THROUGHPUT_GAIN = 0.10
SATURATION_LATENCY_GROWTH = 0.25

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}

Runs = list[AnalyticsRun]


@dataclass(frozen=True)
class Rule:
    name: str
    label: str
    evaluate: Callable[[Runs], list[Insight]]
    # Runs (or sweeps) the rule had the measurements to judge.
    count_measured: Callable[[Runs], int]
    unit: str
    missing: str
    # Set when runs can be over the limit without a finding of this rule's own.
    count_unreported: Callable[[Runs], int] = lambda runs: 0
    unreported_reason: str = ""


def _ms(value: float) -> str:
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"


def _percent(fraction: float) -> str:
    return f"{fraction * 100:.1f}%"


def _requests(run: AnalyticsRun) -> str:
    return f"{run.failed_requests} of {run.total_requests} requests"


def config_label(run: AnalyticsRun) -> str:
    parts = [run.model, run.engine]
    if run.quantization:
        parts.append(run.quantization.upper())
    if run.decoding != STANDARD_DECODING:
        parts.append(run.decoding)
    return " · ".join(parts)


def _by_config(runs: Runs) -> list[Runs]:
    grouped: dict[tuple, Runs] = defaultdict(list)
    for run in runs:
        key = (run.model_id, run.engine_id, run.quantization, run.hardware, run.decoding)
        grouped[key].append(run)
    return list(grouped.values())


def concurrency_sweeps(runs: Runs) -> list[dict[int, Runs]]:
    """Runs that differ only in concurrency, by level in ascending order."""
    sweeps = []
    for config in _by_config(runs):
        by_workload: dict[str, dict[int, Runs]] = defaultdict(lambda: defaultdict(list))
        for run in config:
            by_workload[run.workload][run.concurrency].append(run)
        sweeps += [dict(sorted(levels.items())) for levels in by_workload.values()]
    return [levels for levels in sweeps if len(levels) > 1]


def _median_of(runs: Runs, metric: str) -> float | None:
    values = [value for run in runs if (value := getattr(run, metric)) is not None]
    return median(values) if values else None


def _ids(runs: Runs) -> list[uuid.UUID]:
    return [run.id for run in runs]


def _affected(triggered: Runs, measured: int) -> InsightEvidence:
    return InsightEvidence(label="Runs over the limit", value=f"{len(triggered)} of {measured}")


def _is_remote(run: AnalyticsRun) -> bool:
    return run.engine_type not in LOCALLY_MEASURABLE_LOAD_METRICS


def _high_memory(runs: Runs) -> list[Insight]:
    insights = []
    for config in _by_config(runs):
        measured = [run for run in config if run.gpu_memory_percent is not None]
        triggered = [r for r in measured if (r.gpu_memory_percent or 0) >= MEMORY_WARNING_PERCENT]
        if not triggered:
            continue
        worst = max(triggered, key=lambda run: run.gpu_memory_percent or 0)
        peak = worst.gpu_memory_percent or 0
        insights.append(
            Insight(
                rule="high_memory",
                severity="critical" if peak >= MEMORY_CRITICAL_PERCENT else "warning",
                title="GPU memory is nearly full",
                subject=config_label(worst),
                explanation=(
                    f"GPU memory peaked at {peak:.0f}% of the device at concurrency "
                    f"{worst.concurrency}. That leaves little room for longer prompts or more "
                    "parallel requests before running out of memory."
                ),
                evidence=[
                    InsightEvidence(
                        label="Peak GPU memory",
                        value=f"{peak:.1f}%",
                        threshold=f"{MEMORY_WARNING_PERCENT:.0f}%",
                    ),
                    _affected(triggered, len(measured)),
                ],
                recommendations=[
                    "Compare a lower-precision build (INT8, INT4, AWQ, GPTQ or GGUF) on the "
                    "Quantization page, and check its quality.",
                    "Try a smaller model if quantization is not enough.",
                    "Lower the maximum context length or concurrency to shrink the KV cache.",
                ],
                caveat=(
                    "vLLM and SGLang reserve most of the GPU up front for their KV cache, so high "
                    "usage can be normal for them."
                    if _is_remote(worst)
                    else None
                ),
                run_ids=_ids(triggered),
            )
        )
    return insights


def _queue_ratio(run: AnalyticsRun) -> float | None:
    if run.queue_wait_avg_ms is None or not run.latency_avg_ms:
        return None
    return run.queue_wait_avg_ms / run.latency_avg_ms


def _high_queue_wait(runs: Runs) -> list[Insight]:
    """One finding for all configurations: the wait mostly reflects how many
    requests each benchmark submits, so one per configuration only repeats."""
    measured = [run for run in runs if _queue_ratio(run) is not None]
    triggered = [
        run
        for run in measured
        if (_queue_ratio(run) or 0) >= QUEUE_TO_LATENCY_RATIO
        and (run.queue_wait_avg_ms or 0) >= MIN_QUEUE_WAIT_MS
    ]
    if not triggered:
        return []
    worst = max(triggered, key=lambda run: _queue_ratio(run) or 0)
    ratio = _queue_ratio(worst) or 0
    others = len(_by_config(triggered)) - 1
    return [
        Insight(
            rule="high_queue_wait",
            severity="info",
            title="Requests wait longer than they run",
            subject=config_label(worst) + (f", and {others} more" if others else ""),
            explanation=(
                f"At concurrency {worst.concurrency}, requests waited "
                f"{_ms(worst.queue_wait_avg_ms or 0)} on average for a free slot, "
                f"{ratio:.1f} times the {_ms(worst.latency_avg_ms or 0)} they took to run. All "
                f"{worst.total_requests} requests were submitted at once, so this follows from "
                "the benchmark's settings and is not a fault by itself."
            ),
            evidence=[
                InsightEvidence(
                    label="Queue wait / latency",
                    value=f"{ratio:.1f}x",
                    threshold=f"{QUEUE_TO_LATENCY_RATIO:.0f}x",
                ),
                InsightEvidence(label="Concurrency", value=str(worst.concurrency)),
                InsightEvidence(label="Requests submitted", value=str(worst.total_requests)),
                _affected(triggered, len(measured)),
            ],
            recommendations=[
                "Run a load test at higher concurrency to see whether throughput still grows.",
                "Check that the engine batches parallel requests (continuous batching in vLLM "
                "and SGLang).",
                "If throughput is already flat, add capacity instead of concurrency.",
            ],
            caveat=(
                "This shows how a burst of requests is absorbed, not the wait under steady traffic."
            ),
            run_ids=_ids(triggered),
        )
    ]


def _ttft_growth(config: Runs, run: AnalyticsRun) -> tuple[int, float] | None:
    """Lowest measured concurrency for the same workload and the TTFT ratio to it."""
    peers = [
        peer
        for peer in config
        if peer.workload == run.workload and peer.concurrency < run.concurrency and peer.ttft_p95_ms
    ]
    if not peers or run.ttft_p95_ms is None:
        return None
    lowest = min(peer.concurrency for peer in peers)
    base = _median_of([peer for peer in peers if peer.concurrency == lowest], "ttft_p95_ms")
    return (lowest, run.ttft_p95_ms / base) if base else None


def _high_ttft(runs: Runs) -> list[Insight]:
    prompt = "Prompt processing: retest with shorter prompts, and enable prefix caching if prompts "
    prompt += "share a prefix."
    queueing = "Queue delays: compare TTFT across concurrency levels and check the engine's "
    queueing += "pending-request count."
    loading = "Model loading: check that the server keeps the model in memory between requests."
    insights = []
    for config in _by_config(runs):
        measured = [run for run in config if run.ttft_p95_ms is not None]
        triggered = [run for run in measured if (run.ttft_p95_ms or 0) >= TTFT_WARNING_MS]
        if not triggered:
            continue
        worst = max(triggered, key=lambda run: run.ttft_p95_ms or 0)
        value = worst.ttft_p95_ms or 0
        explanation = (
            f"The slowest 5% of requests waited at least {_ms(value)} for their first token, with "
            f"{worst.input_tokens}-token prompts at concurrency {worst.concurrency}."
        )
        evidence = [
            InsightEvidence(label="TTFT P95", value=_ms(value), threshold=_ms(TTFT_WARNING_MS)),
            _affected(triggered, len(measured)),
        ]
        recommendations = [prompt, queueing, loading]
        growth = _ttft_growth(config, worst)
        if growth:
            lowest, ratio = growth
            evidence.append(
                InsightEvidence(label=f"TTFT vs. concurrency {lowest}", value=f"{ratio:.1f}x")
            )
            if ratio >= TTFT_GROWTH_RATIO:
                recommendations = [queueing, prompt, loading]
                explanation += (
                    f" It was {ratio:.1f} times lower at concurrency {lowest}, which points to "
                    "queueing inside the engine."
                )
            elif ratio <= TTFT_SIMILAR_RATIO:
                explanation += (
                    f" It was similar at concurrency {lowest}, which points to prompt processing "
                    "rather than queueing."
                )
        insights.append(
            Insight(
                rule="high_ttft",
                severity="critical" if value >= TTFT_CRITICAL_MS else "warning",
                title="Slow time to first token",
                subject=config_label(worst),
                explanation=explanation,
                evidence=evidence,
                recommendations=recommendations,
                caveat=(
                    "Warm-up requests run first and are not counted, so one-time model loading "
                    "should not be included. Time spent waiting for a benchmark slot is reported "
                    "separately as queue wait."
                ),
                run_ids=_ids(triggered),
            )
        )
    return insights


def _utilization_advice(utilization: float | None) -> str:
    if utilization is None:
        return (
            "GPU utilization was not recorded for this run. Run the worker's GPU monitoring during "
            "a benchmark to see whether the GPU is the limit."
        )
    if utilization < LOW_GPU_UTILIZATION_PERCENT:
        return (
            f"The GPU averaged only {utilization:.0f}% utilization, so look for a limit outside "
            "it: CPU work, small batches, or layers running on the CPU."
        )
    if utilization >= HIGH_GPU_UTILIZATION_PERCENT:
        return (
            f"The GPU averaged {utilization:.0f}% utilization, so it is likely the limit: try "
            "quantization, a smaller model or a faster GPU."
        )
    return (
        f"The GPU averaged {utilization:.0f}% utilization, which does not single out a cause. "
        "Profile a run to find it."
    )


def _slow_generation(runs: Runs) -> list[Insight]:
    insights = []
    for config in _by_config(runs):
        measured = [run for run in config if run.time_per_output_token_ms is not None]
        triggered = [r for r in measured if (r.time_per_output_token_ms or 0) >= SLOW_TOKEN_MS]
        if not triggered:
            continue
        worst = max(triggered, key=lambda run: run.time_per_output_token_ms or 0)
        gap = worst.time_per_output_token_ms or 0
        evidence = [
            InsightEvidence(
                label="Time per output token",
                value=_ms(gap),
                threshold=_ms(SLOW_TOKEN_MS),
            ),
            InsightEvidence(
                label="Total throughput", value=f"{worst.throughput_tokens_per_sec or 0:.1f} tok/s"
            ),
            _affected(triggered, len(measured)),
        ]
        if worst.gpu_utilization_percent is not None:
            evidence.append(
                InsightEvidence(
                    label="Average GPU utilization", value=f"{worst.gpu_utilization_percent:.0f}%"
                )
            )
        insights.append(
            Insight(
                rule="slow_generation",
                severity="warning",
                title="Slow token generation",
                subject=config_label(worst),
                explanation=(
                    f"After the first token, each further token took {_ms(gap)} at concurrency "
                    f"{worst.concurrency}, about {1000 / gap:.1f} tokens per second for each "
                    "request."
                ),
                evidence=evidence,
                recommendations=[
                    _utilization_advice(worst.gpu_utilization_percent),
                    "Compare output token throughput at lower concurrency: if each request speeds "
                    "up, requests are competing for the same compute.",
                ],
                caveat="Token counts are estimated from the text, so treat this as approximate.",
                run_ids=_ids(triggered),
            )
        )
    return insights


def _worst_error_level(levels: dict[int, Runs]) -> tuple[Runs, float, float] | None:
    """Runs at the level with the most errors, its error rate and the rate at
    the lowest level, if errors rose with concurrency."""
    rates = {
        level: sum(run.failed_requests for run in runs) / total
        for level, runs in levels.items()
        if (total := sum(run.total_requests for run in runs))
    }
    if len(rates) < 2:
        return None
    lowest = min(rates)
    worst = max((level for level in rates if level != lowest), key=lambda level: rates[level])
    failed = sum(run.failed_requests for run in levels[worst])
    if rates[worst] - rates[lowest] < ERROR_RATE_LIMIT or failed < MIN_FAILED_REQUESTS:
        return None
    return levels[worst], rates[worst], rates[lowest]


def _errors_under_concurrency(runs: Runs) -> list[Insight]:
    insights = []
    for levels in concurrency_sweeps(runs):
        found = _worst_error_level(levels)
        if found is None:
            continue
        worst_runs, rate, base_rate = found
        lowest, worst = next(iter(levels)), worst_runs[0]
        insights.append(
            Insight(
                rule="errors_under_concurrency",
                severity="critical" if rate >= ERROR_RATE_CRITICAL else "warning",
                title="Errors rise with concurrency",
                subject=config_label(worst),
                explanation=(
                    f"{_percent(rate)} of requests failed at concurrency {worst.concurrency}, up "
                    f"from {_percent(base_rate)} at concurrency {lowest} on the same workload."
                ),
                evidence=[
                    InsightEvidence(
                        label="Increase in error rate",
                        value=f"{(rate - base_rate) * 100:.1f} points",
                        threshold=f"{ERROR_RATE_LIMIT * 100:.0f} points",
                    ),
                    InsightEvidence(
                        label=f"Failed at concurrency {worst.concurrency}",
                        value=f"{sum(r.failed_requests for r in worst_runs)} of "
                        f"{sum(r.total_requests for r in worst_runs)} requests",
                    ),
                ],
                recommendations=[
                    "Check the server's capacity at this load: memory, and the engine log for "
                    "rejected or evicted requests.",
                    "Check request limits: the engine's maximum parallel sequences, proxy rate "
                    "limits and the engine timeout configured here.",
                    f"Until that is resolved, stay below concurrency {worst.concurrency}.",
                ],
                caveat=None,
                run_ids=_ids(worst_runs),
            )
        )
    return insights


def _high_error_rate(runs: Runs) -> list[Insight]:
    explained = {
        run_id for insight in _errors_under_concurrency(runs) for run_id in insight.run_ids
    }
    insights = []
    for config in _by_config(runs):
        measured = [run for run in config if run.error_rate is not None]
        triggered = [
            run
            for run in measured
            if (run.error_rate or 0) >= ERROR_RATE_LIMIT
            and run.failed_requests >= MIN_FAILED_REQUESTS
            and run.id not in explained
        ]
        if not triggered:
            continue
        worst = max(triggered, key=lambda run: run.error_rate or 0)
        rate = worst.error_rate or 0
        insights.append(
            Insight(
                rule="high_error_rate",
                severity="critical" if rate >= ERROR_RATE_CRITICAL else "warning",
                title="Requests are failing",
                subject=config_label(worst),
                explanation=(
                    f"{_requests(worst)} failed at concurrency {worst.concurrency}. Latency and "
                    "throughput only describe the requests that succeeded."
                ),
                evidence=[
                    InsightEvidence(
                        label="Error rate",
                        value=_percent(rate),
                        threshold=_percent(ERROR_RATE_LIMIT),
                    ),
                    _affected(triggered, len(measured)),
                ],
                recommendations=[
                    "Check that the engine is reachable and its log for the failing requests.",
                    "If requests time out, raise the engine timeout or shorten the output.",
                    "Run a load test to see whether the failures depend on concurrency.",
                ],
                caveat=None,
                run_ids=_ids(triggered),
            )
        )
    return insights


def _sweep_points(levels: dict[int, Runs]) -> list[tuple[int, float, float]]:
    """(concurrency, throughput, P95 latency) for the levels that have both."""
    points = []
    for level, runs in levels.items():
        throughput = _median_of(runs, "throughput_tokens_per_sec")
        latency = _median_of(runs, "latency_p95_ms")
        if throughput and latency:
            points.append((level, throughput, latency))
    return points


def _throughput_saturation(runs: Runs) -> list[Insight]:
    insights = []
    for levels in concurrency_sweeps(runs):
        points = _sweep_points(levels)
        for index, (level, throughput, latency) in enumerate(points[:-1]):
            # Judge against every higher level, so one noisy step is not a plateau.
            best_later = max(point[1] for point in points[index + 1 :])
            last_level, last_throughput, last_latency = points[-1]
            gain = best_later / throughput - 1
            growth = last_latency / latency - 1
            if gain >= SATURATION_THROUGHPUT_GAIN or growth < SATURATION_LATENCY_GROWTH:
                continue
            sample = levels[level][0]
            insights.append(
                Insight(
                    rule="throughput_saturation",
                    severity="info",
                    title=f"Throughput levels off at concurrency {level}",
                    subject=config_label(sample),
                    explanation=(
                        f"Going from concurrency {level} to {last_level} changed throughput from "
                        f"{throughput:.1f} to {last_throughput:.1f} tok/s, while P95 latency rose "
                        f"from {_ms(latency)} to {_ms(last_latency)}."
                    ),
                    evidence=[
                        InsightEvidence(
                            label="Best throughput gain above this level",
                            value=f"{gain * 100:+.1f}%",
                            threshold=f"under {SATURATION_THROUGHPUT_GAIN * 100:.0f}%",
                        ),
                        InsightEvidence(
                            label="P95 latency increase",
                            value=f"{growth * 100:+.0f}%",
                            threshold=f"{SATURATION_LATENCY_GROWTH * 100:.0f}%",
                        ),
                    ],
                    recommendations=[
                        f"Limit parallel requests to about {level} per server for this workload.",
                        "To serve more traffic, add replicas or a faster GPU, or review the "
                        "engine's batch size limit.",
                    ],
                    caveat=None,
                    run_ids=_ids([run for level_runs in levels.values() for run in level_runs]),
                )
            )
            break
    return insights


def _count(metric: str) -> Callable[[Runs], int]:
    return lambda runs: sum(getattr(run, metric) is not None for run in runs)


def _count_sweeps(runs: Runs) -> int:
    return len(concurrency_sweeps(runs))


NO_SWEEP = "Needs runs of one configuration and workload at two or more concurrency levels."

RULES = (
    Rule(
        "high_memory",
        "GPU memory",
        _high_memory,
        _count("gpu_memory_percent"),
        "runs",
        "No GPU memory samples were recorded for these runs.",
    ),
    Rule(
        "high_queue_wait",
        "Queue wait",
        _high_queue_wait,
        lambda runs: sum(_queue_ratio(run) is not None for run in runs),
        "runs",
        "No run has both a queue wait and a latency.",
    ),
    Rule(
        "high_ttft",
        "Time to first token",
        _high_ttft,
        _count("ttft_p95_ms"),
        "runs",
        "No run recorded a first token.",
    ),
    Rule(
        "slow_generation",
        "Generation speed",
        _slow_generation,
        _count("time_per_output_token_ms"),
        "runs",
        "No run generated enough tokens to measure.",
    ),
    Rule(
        "errors_under_concurrency",
        "Errors under load",
        _errors_under_concurrency,
        _count_sweeps,
        "sweeps",
        NO_SWEEP,
    ),
    Rule(
        "high_error_rate",
        "Error rate",
        _high_error_rate,
        _count("error_rate"),
        "runs",
        "No run attempted any requests.",
        lambda runs: sum((run.error_rate or 0) >= ERROR_RATE_LIMIT for run in runs),
        f"Runs over {ERROR_RATE_LIMIT * 100:.0f}% that are listed under Errors under load or have "
        f"fewer than {MIN_FAILED_REQUESTS} failures",
    ),
    Rule(
        "throughput_saturation",
        "Concurrency scaling",
        _throughput_saturation,
        lambda runs: sum(len(_sweep_points(levels)) > 1 for levels in concurrency_sweeps(runs)),
        "sweeps",
        NO_SWEEP,
    ),
)


def _check(rule: Rule, runs: Runs, found: list[Insight]) -> InsightCheck:
    measured = rule.count_measured(runs)
    if not measured:
        return InsightCheck(
            rule=rule.name, label=rule.label, status="not_measured", detail=rule.missing
        )
    total = f" of {len(runs)}" if rule.unit == "runs" else ""
    unreported = 0 if found else rule.count_unreported(runs)
    note = f" {rule.unreported_reason}: {unreported}." if unreported else ""
    return InsightCheck(
        rule=rule.name,
        label=rule.label,
        status="triggered" if found or unreported else "clear",
        detail=f"Checked {measured}{total} {rule.unit}.{note}",
    )


def generate_insights(runs: Runs) -> tuple[list[Insight], list[InsightCheck]]:
    results = [(rule, rule.evaluate(runs)) for rule in RULES]
    insights = sorted(
        (insight for _, found in results for insight in found),
        key=lambda insight: SEVERITY_ORDER[insight.severity],
    )
    return insights, [_check(rule, runs, found) for rule, found in results]
