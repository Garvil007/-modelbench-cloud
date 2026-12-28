"""JSON and CSV exports of a benchmark report."""

import csv
import io
import json
import re
import uuid
from collections.abc import Iterator

from app.schemas.reports import ReportContent
from app.services.report_builder import METRICS

DEMO_NOTICE = "DEMO DATA: these are not real benchmark measurements."
CSV_COLUMNS = (
    "record_type",
    "data_source",
    "benchmark_id",
    "request_number",
    "success",
    "ttft_ms",
    "latency_ms",
    "queue_wait_ms",
    "input_tokens",
    "output_tokens",
    "error_type",
    "metric",
    "value",
    "unit",
)
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

CsvRow = dict[str, object]


def file_name(report_id: uuid.UUID, content: ReportContent) -> str:
    """Name without extension. Demo reports say so even outside the app."""
    slug = re.sub(r"[^a-z0-9]+", "-", content.model.name.lower()).strip("-")[:60] or "model"
    prefix = "DEMO-" if content.is_demo else ""
    return f"{prefix}benchmark-report-{slug}-{report_id.hex[:8]}"


def render_json(report_id: uuid.UUID, title: str, content: ReportContent) -> bytes:
    document = {
        "report_id": str(report_id),
        "title": title,
        "data_source": "demo" if content.is_demo else "measured",
        **({"notice": DEMO_NOTICE} if content.is_demo else {}),
        **content.model_dump(mode="json"),
    }
    return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False).encode()


def _safe_cell(value: object) -> object:
    """Keeps a spreadsheet from running text as a formula."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return f"'{value}"
    return value


def _request_rows(content: ReportContent) -> Iterator[CsvRow]:
    for item in content.requests or []:
        fields = item.model_dump(exclude={"request"})
        yield {"record_type": "request", "request_number": item.request, **fields}
    # Sorted separately, so these are not numbered: position does not identify a request.
    samples = {
        "latency_ms": content.latency_samples_ms or [],
        "ttft_ms": content.ttft_samples_ms or [],
    }
    for metric, values in samples.items():
        for value in values:
            yield {
                "record_type": "unpaired_sample",
                "metric": metric,
                "value": value,
                "unit": "ms",
            }


def _aggregate_rows(content: ReportContent) -> Iterator[CsvRow]:
    for metric in METRICS:
        yield {
            "record_type": "aggregate",
            "metric": metric.key,
            "value": content.results.get(metric.key),
            "unit": metric.unit,
        }


def render_csv(content: ReportContent) -> bytes:
    """One table: request rows fill the request columns, aggregate rows the
    metric, value and unit columns. Empty means not measured."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, CSV_COLUMNS, restval="", lineterminator="\r\n")
    writer.writeheader()
    shared = {
        "data_source": "demo" if content.is_demo else "measured",
        "benchmark_id": str(content.benchmark.id),
    }
    for rows in (_request_rows(content), _aggregate_rows(content)):
        writer.writerows({k: _safe_cell(v) for k, v in {**shared, **row}.items()} for row in rows)
    return buffer.getvalue().encode()
