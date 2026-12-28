import asyncio
import uuid

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import reports as crud
from app.db.session import get_db
from app.models.enums import EngineType
from app.schemas.common import ApiEnvelope
from app.schemas.reports import ReportCreate, ReportDetail, ReportFormat, ReportList
from app.services.report_export import file_name, render_csv, render_json
from app.services.report_pdf import render_pdf
from app.services.report_view import report_detail, report_summary

router = APIRouter(prefix="/reports", tags=["reports"])

MEDIA_TYPES: dict[ReportFormat, str] = {
    "pdf": "application/pdf",
    "json": "application/json",
    "csv": "text/csv; charset=utf-8",
}


@router.post("", response_model=ApiEnvelope[ReportDetail], status_code=status.HTTP_201_CREATED)
async def create_report(
    payload: ReportCreate, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ReportDetail]:
    """Freezes a completed benchmark's configuration and results in a report."""
    report = await crud.create_report(db, payload)
    return ApiEnvelope(success=True, data=report_detail(report))


@router.get("", response_model=ApiEnvelope[ReportList])
async def list_reports(
    search: str | None = Query(default=None, max_length=200),
    engine_type: EngineType | None = None,
    quantization: str | None = Query(default=None, max_length=50),
    is_demo: bool | None = None,
    days: int | None = Query(default=None, ge=1, le=3650),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[ReportList]:
    filters = crud.ReportFilters(
        search=(search or "").strip() or None,
        engine_type=engine_type,
        quantization=quantization,
        is_demo=is_demo,
        days=days,
    )
    reports, total = await crud.list_reports(db, filters, skip, limit)
    items = [report_summary(report) for report in reports]
    return ApiEnvelope(success=True, data=ReportList(items=items, total=total))


@router.get("/{report_id}", response_model=ApiEnvelope[ReportDetail])
async def get_report(
    report_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ReportDetail]:
    return ApiEnvelope(success=True, data=report_detail(await crud.get_report(db, report_id)))


@router.get("/{report_id}/download", response_class=Response)
async def download_report(
    report_id: uuid.UUID,
    file_format: ReportFormat = Query(alias="format"),
    db: AsyncSession = Depends(get_db),
) -> Response:
    report = await crud.get_report(db, report_id)
    if file_format == "pdf":
        # Page layout is slow enough to hold up other requests.
        body = await asyncio.to_thread(render_pdf, report_detail(report))
    elif file_format == "json":
        body = render_json(report.id, report.title, report.content)
    else:
        body = render_csv(report.content)
    name = f"{file_name(report.id, report.content)}.{file_format}"
    return Response(
        content=body,
        media_type=MEDIA_TYPES[file_format],
        headers={
            "Content-Disposition": f'attachment; filename="{name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )
