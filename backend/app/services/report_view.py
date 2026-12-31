"""Turns report content into labelled text, shared by the web page and the PDF."""

from datetime import UTC, datetime

from app.crud.reports import StoredReport
from app.models.enums import EngineType
from app.schemas.reports import (
    ComparisonRow,
    ComparisonView,
    ReportContent,
    ReportDetail,
    ReportSection,
    ReportSummary,
    SectionRow,
)
from app.services.report_builder import METRICS_BY_KEY
from app.services.report_export import file_name

NOT_MEASURED = "Not measured"
NOT_RECORDED = "Not recorded"

ENGINE_LABELS = {
    EngineType.TRANSFORMERS: "Transformers",
    EngineType.VLLM: "vLLM",
    EngineType.SGLANG: "SGLang",
    EngineType.LLAMACPP: "llama.cpp",
}
SOURCE_LABELS = {
    "benchmark": "Single benchmark",
    "load_test": "Load test",
    "quantization": "Quantization comparison",
}
GPU_MEMORY_NOTES = {
    "device_samples": "Peak of the whole GPU during the run, including anything else using it.",
    "process_peak": "Peak memory held by the model process.",
    "process_allocated": "Memory held by the model process at the end of the run, not a peak.",
}
TTFT_KEYS = ("ttft_avg_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p95_ms", "ttft_p99_ms")
LATENCY_KEYS = (
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_avg_ms",
    "time_per_output_token_ms",
    "queue_wait_avg_ms",
    "queue_wait_p95_ms",
)
THROUGHPUT_KEYS = (
    "throughput_tokens_per_sec",
    "total_tokens_per_sec",
    "requests_per_sec",
    "duration_seconds",
    "total_requests",
    "successful_requests",
    "failed_requests",
    "error_rate",
    "input_token_count",
    "total_tokens_generated",
)
GPU_KEYS = (
    "gpu_memory_mb",
    "gpu_memory_percent",
    "gpu_utilization_percent",
    "process_memory_mb",
)


def format_value(value: float | None, unit: str) -> str:
    if value is None:
        return NOT_MEASURED
    if unit == "count":
        return f"{value:,.0f}"
    if unit == "fraction":
        return f"{value * 100:.1f}%"
    if unit == "percent":
        return f"{value:.1f}%"
    decimals = 1 if abs(value) >= 100 else 2
    return f"{value:,.{decimals}f} {unit}"


def _time(value: datetime | None) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC") if value else NOT_RECORDED


def _text(value: object, suffix: str = "") -> str:
    return f"{value}{suffix}" if value not in (None, "") else NOT_RECORDED


def _section(title: str, rows: dict[str, str], note: str | None = None) -> ReportSection:
    return ReportSection(
        title=title,
        rows=[SectionRow(label=label, value=value) for label, value in rows.items()],
        note=note,
    )


def _metric_section(
    title: str, content: ReportContent, keys: tuple[str, ...], note: str | None = None
) -> ReportSection:
    metrics = [METRICS_BY_KEY[key] for key in keys]
    rows = {m.label: format_value(content.results.get(m.key), m.unit) for m in metrics}
    return _section(title, rows, note)


def _setup_sections(content: ReportContent) -> list[ReportSection]:
    model, engine, workload = content.model, content.engine, content.workload
    parameters = model.parameters_billion
    return [
        _section(
            "Execution",
            {
                "Benchmark ID": str(content.benchmark.id),
                "Started": _time(content.benchmark.started_at),
                "Completed": _time(content.benchmark.completed_at),
                "Run type": SOURCE_LABELS[content.benchmark.source],
            },
        ),
        _section(
            "Model",
            {
                "Name": model.name,
                "Provider": model.provider,
                "Family": _text(model.family),
                "Parameters": _text(f"{parameters:g}" if parameters else None, " billion"),
                "Context length": _text(model.context_length, " tokens"),
                "Architecture": _text(model.architecture),
                "License": _text(model.license),
                "Hugging Face ID": _text(model.hf_model_id),
            },
        ),
        _section(
            "Inference engine",
            {
                "Name": engine.name,
                "Type": ENGINE_LABELS[engine.engine_type],
                "Version": _text(engine.version),
                "Served model": _text(engine.model_path),
                "Data type": engine.dtype,
                "Device": engine.device,
            },
        ),
        _hardware_section(content),
        _quantization_section(content),
        _section(
            "Workload",
            {
                "Prompt dataset": workload.prompt_dataset,
                "Requests": f"{workload.num_requests:,}",
                "Concurrency": str(workload.concurrency),
                "Batch size setting": str(workload.batch_size),
                "Input tokens": f"{workload.input_tokens:,}",
                "Expected output tokens": f"{workload.output_tokens:,}",
                "Maximum output tokens": f"{workload.max_output_tokens:,}",
                "Temperature": f"{workload.temperature:g}",
            },
            "The batch size is recorded with the run. The benchmark controls load through "
            "concurrency only.",
        ),
    ]


def _hardware_section(content: ReportContent) -> ReportSection:
    hardware = content.hardware
    note = None if hardware.is_model_on_worker else "The worker is not the model server."
    return _section(
        "Hardware",
        {
            "Hardware": hardware.label,
            "GPU": _text(hardware.gpu_name),
            "GPU memory size": _text(hardware.gpu_memory_gb, " GB"),
            "Worker platform": _text(hardware.worker_platform),
            "Worker CPU cores": _text(hardware.worker_cpu_count),
            "Worker Python": _text(hardware.worker_python_version),
        },
        note,
    )


def _quantization_section(content: ReportContent) -> ReportSection:
    quantization = content.quantization
    method = quantization.method
    source = "Applied when loading" if quantization.applied_by_worker else "Label only, not checked"
    return _section(
        "Quantization",
        {
            "Method": method.upper() if method else "Not specified",
            "How it was set": source if method else "Engine default",
            "Model load time": format_value(quantization.model_load_time_seconds, "s"),
            "Model size on disk": format_value(quantization.model_size_disk_gb, "GB"),
        },
    )


def _quality_section(content: ReportContent) -> ReportSection:
    rows = {
        score.source_label: f"{format_value(score.score, 'fraction')} ({score.examples} examples)"
        for score in content.quality
    }
    if not rows:
        return _section(
            "Quality evaluation",
            {"Quality": NOT_MEASURED},
            "No quality evaluation exists for this model, engine and quantization.",
        )
    return _section(
        "Quality evaluation", rows, "Scores from different datasets are not comparable."
    )


def report_sections(content: ReportContent) -> list[ReportSection]:
    memory_note = GPU_MEMORY_NOTES.get(content.gpu_memory_source or "")
    return [
        *_setup_sections(content),
        _metric_section("Time to first token (TTFT)", content, TTFT_KEYS),
        _metric_section("Latency", content, LATENCY_KEYS),
        _metric_section("Throughput and reliability", content, THROUGHPUT_KEYS),
        _metric_section("GPU memory and utilization", content, GPU_KEYS, memory_note),
        _quality_section(content),
    ]


def _comparison_view(row: ComparisonRow) -> ComparisonView:
    if row.baseline is None or row.current is None:
        change = "Not comparable"
    elif row.unit == "fraction":
        change = f"{(row.current - row.baseline) * 100:+.1f} points"
    elif row.change_percent is None:
        change = "No change" if row.current == row.baseline else "Baseline is zero"
    else:
        change = f"{row.change_percent:+.1f}%"
    return ComparisonView(
        label=row.label,
        baseline=format_value(row.baseline, row.unit),
        current=format_value(row.current, row.unit),
        change=change,
        verdict=row.verdict,
    )


def report_summary(report: StoredReport) -> ReportSummary:
    content = report.content
    return ReportSummary(
        id=report.id,
        job_id=report.job_id,
        title=report.title,
        summary=report.summary,
        created_at=report.created_at,
        is_demo=content.is_demo,
        model=content.model.name,
        engine=content.engine.name,
        engine_type=content.engine.engine_type,
        quantization=content.quantization.method,
        hardware=content.hardware.label,
        benchmark_completed_at=content.benchmark.completed_at,
        has_baseline=content.baseline is not None,
        file_name=file_name(report.id, content),
    )


def report_detail(report: StoredReport) -> ReportDetail:
    content = report.content
    baseline = content.baseline
    return ReportDetail(
        **report_summary(report).model_dump(),
        sections=report_sections(content),
        baseline_label=(
            f"{baseline.label}, completed {_time(baseline.completed_at)}" if baseline else None
        ),
        baseline_note=content.baseline_note,
        baseline_differences=baseline.differences if baseline else [],
        comparison=[_comparison_view(row) for row in baseline.rows] if baseline else [],
        observations=content.observations,
        notes=content.notes,
    )
