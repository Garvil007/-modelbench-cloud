from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.crud import analytics as crud
from app.db.session import get_db
from app.schemas.analytics import (
    MAX_ANALYTICS_RUNS,
    AnalyticsRunList,
    ComparisonRequest,
    ComparisonResult,
)
from app.schemas.common import ApiEnvelope
from app.services.performance_comparison import comparability_warnings, group_runs
from app.services.performance_insights import generate_insights

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/runs", response_model=ApiEnvelope[AnalyticsRunList])
async def list_runs(
    days: int | None = Query(default=None, ge=1, le=3650),
    limit: int = Query(default=500, ge=1, le=MAX_ANALYTICS_RUNS),
    db: AsyncSession = Depends(get_db),
) -> ApiEnvelope[AnalyticsRunList]:
    """The most recent completed runs, oldest first."""
    since = datetime.now(UTC) - timedelta(days=days) if days else None
    runs, total = await crud.list_analytics_runs(db, since, limit)
    return ApiEnvelope(success=True, data=AnalyticsRunList(runs=runs, total=total))


@router.post("/compare", response_model=ApiEnvelope[ComparisonResult])
async def compare_runs(
    payload: ComparisonRequest, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[ComparisonResult]:
    """Group summaries and optimization insights for the given runs. Reads
    only; it is a POST because the list of runs can be long."""
    runs = await crud.get_analytics_runs(db, payload.run_ids)
    insights, checks = generate_insights(runs)
    result = ComparisonResult(
        group_by=payload.group_by,
        groups=group_runs(runs, payload.group_by),
        warnings=comparability_warnings(runs, payload.group_by),
        insights=insights,
        checks=checks,
    )
    return ApiEnvelope(success=True, data=result)
