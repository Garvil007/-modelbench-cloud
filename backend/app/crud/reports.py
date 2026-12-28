"""Creates and reads benchmark reports."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import ColumnElement, String, cast, func, not_, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TEXT, array
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.crud.analytics import get_analytics_runs
from app.models.enums import EngineType, JobStatus
from app.models.tables import BenchmarkJob, BenchmarkReport, InferenceEngine
from app.schemas.reports import ReportContent, ReportCreate
from app.services.performance_insights import config_label
from app.services.report_builder import BenchmarkData, build_report_content, is_demo_job

NO_BASELINE = "No baseline was selected for this report."
IS_BASELINE = "This run is the baseline of its quantization comparison."
BASELINE_UNAVAILABLE = "The baseline of this quantization comparison has no completed result."
BASELINE_MIXED = (
    "Not compared: only one of this run and its comparison baseline is marked as demo data."
)
BASELINE_SELECTED = "Compared with the baseline chosen when the report was generated."
BASELINE_FROM_COMPARISON = "Compared with the baseline of its quantization comparison."

# Per-request data, which can be large and is only needed for downloads.
SAMPLE_KEYS = ("requests", "latency_samples_ms", "ttft_samples_ms")


@dataclass(frozen=True)
class StoredReport:
    id: uuid.UUID
    job_id: uuid.UUID
    title: str
    summary: str
    created_at: datetime
    content: ReportContent


@dataclass(frozen=True)
class ReportFilters:
    search: str | None = None
    engine_type: EngineType | None = None
    quantization: str | None = None
    is_demo: bool | None = None
    days: int | None = None


async def _load_job(db: AsyncSession, job_id: uuid.UUID) -> BenchmarkJob:
    job = await db.scalar(
        select(BenchmarkJob)
        .where(BenchmarkJob.id == job_id)
        .options(
            joinedload(BenchmarkJob.result),
            joinedload(BenchmarkJob.model),
            joinedload(BenchmarkJob.inference_engine),
            joinedload(BenchmarkJob.gpu_device),
            joinedload(BenchmarkJob.quantization_result),
            joinedload(BenchmarkJob.quantization_comparison),
        )
    )
    if job is None:
        raise NotFoundError(f"Benchmark job {job_id} not found")
    if job.status != JobStatus.COMPLETED or job.result is None:
        raise ConflictError(f"Benchmark job {job_id} has no completed result to report on")
    return job


async def _comparison_baseline(
    db: AsyncSession, job: BenchmarkJob
) -> tuple[BenchmarkJob | None, str]:
    """The baseline declared by the job's own quantization comparison, if any."""
    comparison = job.quantization_comparison
    if comparison is None:
        return None, NO_BASELINE
    if job.quantization == comparison.baseline_quantization:
        return None, IS_BASELINE
    baseline_id = await db.scalar(
        select(BenchmarkJob.id)
        .join(BenchmarkJob.result)
        .where(
            BenchmarkJob.quantization_comparison_id == comparison.id,
            BenchmarkJob.quantization == comparison.baseline_quantization,
            BenchmarkJob.status == JobStatus.COMPLETED,
        )
        .limit(1)
    )
    if baseline_id is None:
        return None, BASELINE_UNAVAILABLE
    baseline = await _load_job(db, baseline_id)
    if is_demo_job(baseline) != is_demo_job(job):
        return None, BASELINE_MIXED
    return baseline, BASELINE_FROM_COMPARISON


async def _find_baseline(
    db: AsyncSession, job: BenchmarkJob, baseline_job_id: uuid.UUID | None
) -> tuple[BenchmarkJob | None, str]:
    if baseline_job_id is None:
        return await _comparison_baseline(db, job)
    if baseline_job_id == job.id:
        raise InvalidInputError("A benchmark cannot be its own baseline")
    baseline = await _load_job(db, baseline_job_id)
    if is_demo_job(baseline) != is_demo_job(job):
        raise InvalidInputError("Demo data and real measurements cannot be compared in one report")
    return baseline, BASELINE_SELECTED


def _is_demo() -> ColumnElement[bool]:
    """Demo when generated from demo data, or when either run was marked as
    demo afterwards. A report never loses its label."""
    content = BenchmarkReport.content
    baseline_id = content["baseline"]["benchmark_id"].astext
    marked_later = (
        select(BenchmarkJob.id)
        .join(BenchmarkJob.inference_engine)
        .where(
            or_(
                BenchmarkJob.id == BenchmarkReport.job_id,
                cast(BenchmarkJob.id, String) == baseline_id,
            ),
            or_(BenchmarkJob.is_demo, InferenceEngine.is_demo),
        )
        .correlate(BenchmarkReport)
        .exists()
    )
    return or_(content["is_demo"].as_boolean(), marked_later)


def _to_stored(report: BenchmarkReport, content: ReportContent) -> StoredReport:
    if report.job_id is None:
        raise ValueError(f"Report {report.id} is not linked to a benchmark job")
    return StoredReport(
        id=report.id,
        job_id=report.job_id,
        title=report.title,
        summary=report.summary or "",
        created_at=report.created_at,
        content=content,
    )


async def create_report(db: AsyncSession, payload: ReportCreate) -> StoredReport:
    job = await _load_job(db, payload.job_id)
    baseline_job, note = await _find_baseline(db, job, payload.baseline_job_id)
    jobs = [job, baseline_job] if baseline_job else [job]
    runs = {run.id: run for run in await get_analytics_runs(db, [item.id for item in jobs])}
    current, *others = [
        BenchmarkData(item, item.result, runs[item.id]) for item in jobs if item.result
    ]
    content = build_report_content(current, others[0] if others else None, note)

    label = config_label(current.run)
    report = BenchmarkReport(
        job_id=job.id,
        title=payload.title or f"Benchmark report: {label}"[:255],
        summary=" ".join(item.detail for item in content.observations[:2]),
        content=content.model_dump(mode="json"),
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)
    return _to_stored(report, content)


def _conditions(filters: ReportFilters) -> list[ColumnElement[bool]]:
    content = BenchmarkReport.content
    conditions: list[ColumnElement[bool]] = [BenchmarkReport.job_id.is_not(None)]
    if filters.search:
        searched = (
            BenchmarkReport.title,
            content["model"]["name"].astext,
            content["engine"]["name"].astext,
            cast(BenchmarkReport.job_id, String),
            cast(BenchmarkReport.id, String),
        )
        conditions.append(
            or_(*(column.icontains(filters.search, autoescape=True) for column in searched))
        )
    if filters.engine_type:
        conditions.append(content["engine"]["engine_type"].astext == filters.engine_type.value)
    if filters.quantization:
        conditions.append(
            content["quantization"]["method"].astext == filters.quantization.strip().lower()
        )
    if filters.is_demo is not None:
        conditions.append(_is_demo() if filters.is_demo else not_(_is_demo()))
    if filters.days:
        # The column has no time zone and holds UTC.
        since = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=filters.days)
        conditions.append(BenchmarkReport.created_at >= since)
    return conditions


async def list_reports(
    db: AsyncSession, filters: ReportFilters, skip: int, limit: int
) -> tuple[list[StoredReport], int]:
    """Newest first, without per-request data."""
    conditions = _conditions(filters)
    without_samples = BenchmarkReport.content.op("-", return_type=JSONB())(
        cast(array(SAMPLE_KEYS), ARRAY(TEXT))
    )
    rows = await db.execute(
        select(
            BenchmarkReport.id,
            BenchmarkReport.job_id,
            BenchmarkReport.title,
            BenchmarkReport.summary,
            BenchmarkReport.created_at,
            without_samples,
            _is_demo(),
        )
        .where(*conditions)
        .order_by(BenchmarkReport.created_at.desc(), BenchmarkReport.id)
        .offset(skip)
        .limit(limit)
    )
    total = await db.scalar(select(func.count(BenchmarkReport.id)).where(*conditions))
    reports = [
        StoredReport(
            id=report_id,
            job_id=job_id,
            title=title,
            summary=summary or "",
            created_at=created_at,
            content=ReportContent.model_validate({**content, "is_demo": is_demo}),
        )
        for report_id, job_id, title, summary, created_at, content, is_demo in rows
    ]
    return reports, total or 0


async def get_report(db: AsyncSession, report_id: uuid.UUID) -> StoredReport:
    row = (
        await db.execute(
            select(BenchmarkReport, _is_demo()).where(
                BenchmarkReport.id == report_id, BenchmarkReport.job_id.is_not(None)
            )
        )
    ).one_or_none()
    if row is None:
        raise NotFoundError(f"Report {report_id} not found")
    report, is_demo = row
    content = ReportContent.model_validate({**(report.content or {}), "is_demo": is_demo})
    return _to_stored(report, content)
