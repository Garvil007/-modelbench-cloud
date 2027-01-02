"""Builds the frozen content of a benchmark report from stored measurements."""

import math
from datetime import UTC, datetime
from typing import NamedTuple

from app.models.enums import LOCALLY_MEASURABLE_LOAD_METRICS
from app.models.tables import BenchmarkJob, BenchmarkResult
from app.schemas.analytics import STANDARD_DECODING, AnalyticsRun
from app.schemas.reports import (
    ComparisonRow,
    ReportBaseline,
    ReportBenchmark,
    ReportContent,
    ReportEngine,
    ReportHardware,
    ReportModel,
    ReportObservation,
    ReportQuantization,
    ReportWorkload,
    RequestMeasurement,
    Verdict,
)
from app.schemas.speculative import CONFIGURATION_KEY
from app.services.performance_comparison import DIMENSION_LABELS, dimension_value
from app.services.performance_insights import config_label, generate_insights


class Metric(NamedTuple):
    key: str
    label: str
    unit: str
    # None when neither direction is an improvement in itself.
    lower_is_better: bool | None = None


METRICS = (
    Metric("ttft_avg_ms", "TTFT average", "ms", True),
    Metric("ttft_p50_ms", "TTFT P50", "ms", True),
    Metric("ttft_p90_ms", "TTFT P90", "ms", True),
    Metric("ttft_p95_ms", "TTFT P95", "ms", True),
    Metric("ttft_p99_ms", "TTFT P99", "ms", True),
    Metric("latency_avg_ms", "Latency average", "ms", True),
    Metric("latency_p50_ms", "Latency P50", "ms", True),
    Metric("latency_p90_ms", "Latency P90", "ms", True),
    Metric("latency_p95_ms", "Latency P95", "ms", True),
    Metric("latency_p99_ms", "Latency P99", "ms", True),
    Metric("time_per_output_token_ms", "Time per output token", "ms", True),
    Metric("queue_wait_avg_ms", "Queue wait average", "ms", True),
    Metric("queue_wait_p95_ms", "Queue wait P95", "ms", True),
    Metric("throughput_tokens_per_sec", "Output throughput", "tokens/s", False),
    Metric("total_tokens_per_sec", "Total throughput", "tokens/s", False),
    Metric("requests_per_sec", "Request rate", "requests/s", False),
    Metric("total_requests", "Requests", "count"),
    Metric("successful_requests", "Successful requests", "count"),
    Metric("failed_requests", "Failed requests", "count"),
    Metric("error_rate", "Error rate", "fraction", True),
    Metric("input_token_count", "Input tokens", "count"),
    Metric("total_tokens_generated", "Output tokens", "count"),
    Metric("duration_seconds", "Measured duration", "s"),
    Metric("gpu_memory_mb", "GPU memory", "MB", True),
    Metric("gpu_memory_percent", "GPU memory used", "percent", True),
    Metric("gpu_utilization_percent", "GPU utilization", "percent"),
    Metric("process_memory_mb", "Worker process memory", "MB", True),
)
METRICS_BY_KEY = {metric.key: metric for metric in METRICS}

COMPARED_METRICS = (
    "throughput_tokens_per_sec",
    "requests_per_sec",
    "ttft_avg_ms",
    "ttft_p95_ms",
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "time_per_output_token_ms",
    "error_rate",
    "gpu_memory_mb",
)
HEADLINE_METRICS = ("throughput_tokens_per_sec", "latency_p95_ms", "ttft_p95_ms", "gpu_memory_mb")

# Two runs of the same setup differ by a few percent anyway.
SIMILAR_CHANGE_PERCENT = 5.0

TTFT_PREFIX = "ttft_"
QUEUE_PREFIX = "queue_wait_"
# Recorded as 0 by the worker when no request succeeded.
NEEDS_SUCCESS = (
    "latency_avg_ms",
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_tokens_per_sec",
    "total_tokens_per_sec",
    "requests_per_sec",
)
ALWAYS_RECORDED = (
    "total_requests",
    "successful_requests",
    "failed_requests",
    "input_token_count",
    "total_tokens_generated",
    "duration_seconds",
)


class BenchmarkData(NamedTuple):
    """A stored job, its result, and the same run normalized for analytics."""

    job: BenchmarkJob
    result: BenchmarkResult
    run: AnalyticsRun


def _has_queue(run: AnalyticsRun) -> bool:
    """Quantization runs send one request after another, so there is no queue
    to measure. The worker stores 0 for them."""
    return run.source != "quantization"


def _requests(data: BenchmarkData) -> list[RequestMeasurement] | None:
    samples = data.result.request_samples
    if samples is None:
        return None
    unmeasured = {} if _has_queue(data.run) else {"queue_wait_ms": None}
    return [RequestMeasurement.model_validate({**sample, **unmeasured}) for sample in samples]


def _results(data: BenchmarkData) -> dict[str, float | None]:
    result, run = data.result, data.run

    def value(key: str) -> float | None:
        if key.startswith(QUEUE_PREFIX) and not _has_queue(run):
            return None
        if key in ALWAYS_RECORDED:
            return getattr(result, key)
        if key in NEEDS_SUCCESS:
            return getattr(result, key) if result.successful_requests else None
        if key.startswith(TTFT_PREFIX):
            return getattr(result, key) if run.ttft_avg_ms is not None else None
        return getattr(run, key)

    return {metric.key: value(metric.key) for metric in METRICS}


def _is_local(run: AnalyticsRun) -> bool:
    return run.engine_type in LOCALLY_MEASURABLE_LOAD_METRICS


def _hardware(data: BenchmarkData) -> ReportHardware:
    metadata = data.result.hardware_metadata or {}
    usage = metadata.get("resource_usage") or {}
    summary = metadata.get("gpu_summary") or {}
    gpu = data.job.gpu_device
    is_local = _is_local(data.run)
    # The worker's own GPU says nothing about a model served from another machine.
    worker_gpu = (usage.get("gpu_name") or summary.get("device_name")) if is_local else None
    return ReportHardware(
        label=data.run.hardware,
        gpu_name=gpu.name if gpu else worker_gpu,
        gpu_memory_gb=gpu.memory_gb if gpu else None,
        worker_platform=metadata.get("platform"),
        worker_cpu_count=metadata.get("cpu_count"),
        worker_python_version=metadata.get("python_version"),
        is_model_on_worker=is_local,
    )


def _quantization(data: BenchmarkData) -> ReportQuantization:
    details = data.job.quantization_result
    return ReportQuantization(
        method=data.run.quantization,
        applied_by_worker=data.run.source == "quantization" and _is_local(data.run),
        model_load_time_seconds=details.model_load_time_seconds if details else None,
        model_size_disk_gb=details.model_size_disk_gb if details else None,
    )


def _verdict(metric: Metric, baseline: float, current: float) -> Verdict | None:
    if metric.lower_is_better is None:
        return None
    if abs(current - baseline) <= abs(baseline) * SIMILAR_CHANGE_PERCENT / 100:
        return "similar"
    return "better" if (current < baseline) == metric.lower_is_better else "worse"


def compare_metric(metric: Metric, baseline: float | None, current: float | None) -> ComparisonRow:
    change, verdict = None, None
    if baseline is not None and current is not None:
        change = (current - baseline) / baseline * 100 if baseline else None
        verdict = _verdict(metric, baseline, current)
    return ComparisonRow(
        metric=metric.key,
        label=metric.label,
        unit=metric.unit,
        baseline=baseline,
        current=current,
        change_percent=change,
        verdict=verdict,
    )


def _quality_rows(current: AnalyticsRun, baseline: AnalyticsRun) -> list[ComparisonRow]:
    """Scores are only comparable when they come from the same prompts."""
    before = {score.source_key: score for score in baseline.quality}
    return [
        compare_metric(
            Metric(f"quality:{score.source_key}", f"Quality: {score.source_label}", "fraction"),
            before[score.source_key].score,
            score.score,
        )
        for score in current.quality
        if score.source_key in before
    ]


def _baseline(current: BenchmarkData, baseline: BenchmarkData) -> ReportBaseline:
    current_results, baseline_results = _results(current), _results(baseline)
    is_memory_comparable = current.run.gpu_memory_source == baseline.run.gpu_memory_source
    rows = [
        compare_metric(METRICS_BY_KEY[key], baseline_results[key], current_results[key])
        for key in COMPARED_METRICS
        if key != "gpu_memory_mb" or is_memory_comparable
    ]
    values = {
        label: (dimension_value(current.run, key), dimension_value(baseline.run, key))
        for key, label in DIMENSION_LABELS.items()
    }
    return ReportBaseline(
        benchmark_id=baseline.job.id,
        label=config_label(baseline.run),
        completed_at=baseline.job.completed_at,
        results=baseline_results,
        rows=[*rows, *_quality_rows(current.run, baseline.run)],
        differences=[
            f"{label}: {here} here, {there} in the baseline"
            for label, (here, there) in values.items()
            if here != there
        ],
    )


def _baseline_observations(baseline: ReportBaseline) -> list[ReportObservation]:
    caveat = "Each side is a single run, so repeat both before relying on a small gap."
    if len(baseline.differences) > 1:
        caveat = "The runs differ in more than one setting, so the cause of a gap is not isolated."
    observations = []
    for row in baseline.rows:
        if row.metric not in HEADLINE_METRICS or row.change_percent is None:
            continue
        if row.verdict not in ("better", "worse"):
            continue
        direction = "higher" if row.change_percent > 0 else "lower"
        observations.append(
            ReportObservation(
                severity="warning" if row.verdict == "worse" else "info",
                title=f"{row.label} is {row.verdict} than the baseline",
                detail=f"{row.label} is {abs(row.change_percent):.1f}% {direction} than in the "
                f"baseline run ({baseline.label}).",
                caveat=caveat,
            )
        )
    return observations


def _observations(run: AnalyticsRun, baseline: ReportBaseline | None) -> list[ReportObservation]:
    if not run.successful_requests:
        reliability = ReportObservation(
            severity="critical",
            title="No request succeeded",
            detail=f"All {run.total_requests} requests failed, so there are no timings to report.",
        )
    elif run.failed_requests:
        reliability = ReportObservation(
            severity="warning",
            title="Some requests failed",
            detail=f"{run.failed_requests} of {run.total_requests} requests failed. Latency and "
            "throughput cover only the successful ones.",
        )
    else:
        reliability = ReportObservation(
            severity="info",
            title="Every request succeeded",
            detail=f"All {run.total_requests} measured requests completed.",
        )
    insights, _ = generate_insights([run])
    # That insight reports the same failures, with advice.
    is_repeated = run.successful_requests > 0 and any(
        insight.rule == "high_error_rate" for insight in insights
    )
    return [
        *([] if is_repeated else [reliability]),
        *(_baseline_observations(baseline) if baseline else []),
        *(
            ReportObservation(
                severity=insight.severity,
                title=insight.title,
                detail=insight.explanation,
                recommendations=insight.recommendations,
                caveat=insight.caveat,
            )
            for insight in insights
        ),
    ]


def _percentile_note(successes: int) -> str | None:
    """Percentiles are nearest-rank, so in a short run the high ones are the
    slowest request."""
    at_maximum = [
        p for p in (90, 95, 99) if successes and math.ceil(successes * p / 100) >= successes
    ]
    if not at_maximum:
        return None
    *others, last = [f"P{p}" for p in at_maximum]
    names = f"{', '.join(others)} and {last}" if others else last
    return (
        f"Only {successes} requests succeeded, so {names} "
        f"{'are' if len(at_maximum) > 1 else 'is'} simply the slowest request."
    )


def _token_note(data: BenchmarkData) -> str:
    source = (data.result.hardware_metadata or {}).get("token_counts")
    if source == "engine":
        return "Token counts come from the engine's tokenizer."
    return "Token counts are estimated from the text length, so throughput is an estimate too."


def _speculative_note(data: BenchmarkData) -> str:
    note = f"The run was started for a server with speculative decoding ({data.run.decoding})."
    proof = (data.result.hardware_metadata or {}).get(CONFIGURATION_KEY)
    if not proof:
        return f"{note} The worker saved no proof, so this may have been a standard run."
    confirmed = ", ".join(proof.get("verified") or []).replace("_", " ")
    note += f" The server confirmed that it was on, and: {confirmed or 'nothing else'}."
    if unconfirmed := ", ".join(proof.get("unconfirmed") or []).replace("_", " "):
        note += f" Only stated by the user: {unconfirmed}."
    if undeclared := ", ".join(proof.get("undeclared") or []).replace("_", " "):
        note += f" Reported by the server, but not stated by the user: {undeclared}."
    return note


def _notes(data: BenchmarkData) -> list[str]:
    job, run = data.job, data.run
    notes = [
        "Warm-up requests are not counted. Time spent waiting for a free slot is reported as "
        "queue wait and is not part of TTFT or latency.",
        _token_note(data),
    ]
    if note := _percentile_note(run.successful_requests):
        notes.append(note)
    if run.quantization and not _quantization(data).applied_by_worker:
        notes.append(
            "The quantization method is the label entered for this run. The benchmark did not "
            "apply or check it."
        )
    if run.decoding != STANDARD_DECODING:
        notes.append(_speculative_note(data))
    path = job.inference_engine.model_path
    if path and path not in (job.model.hf_model_id, job.model.name):
        notes.append(
            f'The engine is configured to serve "{path}", which does not match the selected '
            f'model "{job.model.name}". The measurements describe what the engine served.'
        )
    if not _is_local(run):
        notes.append(
            "The model ran on a separate server. The worker platform and CPU describe the machine "
            "that sent the requests."
        )
    if data.result.request_samples is None:
        notes.append(
            "This run predates per-request recording. Only sorted latency and TTFT samples are "
            "available, and a value in one list cannot be matched to the other."
        )
        if _is_local(run):
            notes.append(
                "Local Transformers runs of this age may have timed the echoed prompt as output, "
                "which makes TTFT too low and token counts and throughput too high. Run the "
                "benchmark again before relying on those numbers."
            )
    if run.quality:
        notes.append(
            "Quality scores come from evaluations of the same model, engine and quantization, not "
            "from the responses in this benchmark."
        )
    return notes


def is_demo_job(job: BenchmarkJob) -> bool:
    return job.is_demo or job.inference_engine.is_demo


def build_report_content(
    current: BenchmarkData, baseline: BenchmarkData | None, baseline_note: str
) -> ReportContent:
    job, result, run = current
    compared = _baseline(current, baseline) if baseline else None
    requests = _requests(current)
    return ReportContent(
        generated_at=datetime.now(UTC),
        is_demo=is_demo_job(job),
        benchmark=ReportBenchmark(
            id=job.id,
            source=run.source,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        ),
        model=ReportModel.model_validate(job.model, from_attributes=True),
        engine=ReportEngine.model_validate(job.inference_engine, from_attributes=True),
        hardware=_hardware(current),
        quantization=_quantization(current),
        workload=ReportWorkload.model_validate(job, from_attributes=True),
        results=_results(current),
        gpu_memory_source=run.gpu_memory_source,
        quality=run.quality,
        baseline=compared,
        baseline_note=baseline_note,
        observations=_observations(run, compared),
        notes=_notes(current),
        requests=requests,
        latency_samples_ms=result.raw_samples if requests is None else None,
        ttft_samples_ms=result.raw_ttft_samples if requests is None else None,
    )
