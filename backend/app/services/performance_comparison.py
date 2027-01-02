"""Groups benchmark runs by one dimension and summarizes each group."""

from collections import defaultdict
from statistics import median

from app.schemas.analytics import AnalyticsRun, ComparisonGroup, GroupBy, MetricStat

UNSPECIFIED = "Not specified"

COMPARED_METRICS = (
    "throughput_tokens_per_sec",
    "latency_p95_ms",
    "ttft_p95_ms",
    "time_per_output_token_ms",
    "queue_wait_p95_ms",
    "error_rate",
    "gpu_memory_mb",
    "gpu_memory_percent",
    "gpu_utilization_percent",
    "process_memory_mb",
)

DIMENSION_LABELS: dict[str, str] = {
    "model": "model",
    "engine": "inference engine",
    "quantization": "quantization",
    "hardware": "hardware",
    "workload": "workload",
    "concurrency": "concurrency",
    "decoding": "speculative decoding",
}


def dimension_value(run: AnalyticsRun, dimension: str) -> str:
    value = getattr(run, dimension)
    if dimension == "quantization":
        return value.upper() if value else UNSPECIFIED
    return str(value)


def _summarize(runs: list[AnalyticsRun], metric: str) -> MetricStat | None:
    values = [value for run in runs if (value := getattr(run, metric)) is not None]
    if not values:
        return None
    return MetricStat(median=median(values), min=min(values), max=max(values), runs=len(values))


def group_runs(runs: list[AnalyticsRun], group_by: GroupBy) -> list[ComparisonGroup]:
    grouped: dict[str, list[AnalyticsRun]] = defaultdict(list)
    for run in runs:
        grouped[dimension_value(run, group_by)].append(run)
    return [
        ComparisonGroup(
            key=key,
            run_count=len(members),
            metrics={metric: _summarize(members, metric) for metric in COMPARED_METRICS},
        )
        for key, members in sorted(grouped.items())
    ]


def comparability_warnings(runs: list[AnalyticsRun], group_by: GroupBy) -> list[str]:
    """Differences between the groups, other than the one being compared, that
    could explain a gap in their numbers."""
    warnings = []
    confounders = []
    for dimension, label in DIMENSION_LABELS.items():
        if dimension == group_by:
            continue
        values: dict[str, set[str]] = defaultdict(set)
        for run in runs:
            values[dimension_value(run, group_by)].add(dimension_value(run, dimension))
        if len({frozenset(group) for group in values.values()}) > 1:
            confounders.append(label)
    if confounders:
        warnings.append(
            f"The groups also differ in {', '.join(confounders)}, so a gap between them may not "
            f"come from the {DIMENSION_LABELS[group_by]}. Filter to matching runs for a fair "
            "comparison."
        )
    decodings: dict[str, set[str]] = defaultdict(set)
    for run in runs:
        decodings[dimension_value(run, group_by)].add(run.decoding)
    if any(len(group) > 1 for group in decodings.values()):
        # Unlike other settings, this one changes when the same server restarts.
        warnings.append(
            "Some groups mix standard and speculative decoding, or different speculative "
            "settings. Their median describes neither."
        )
    if len({run.gpu_memory_source for run in runs if run.gpu_memory_source}) > 1:
        warnings.append(
            "GPU memory was measured in different ways: device-wide samples count everything on "
            "the GPU, process readings only the model's own memory."
        )
    return warnings
