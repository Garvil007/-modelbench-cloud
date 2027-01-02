import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import limit_jobs
from app.crud import crud
from app.db.session import get_db
from app.models.enums import CompatibilityStatus, EngineType, SpeculativeMethod
from app.schemas.common import ApiEnvelope
from app.schemas.speculative import (
    EngineOptionRead,
    MethodCapabilityRead,
    SpeculativeCapabilityRead,
    SpeculativeCheckRead,
    SpeculativeCheckRequest,
    SpeculativeDetectionRead,
)
from app.services.dispatch import ask_worker
from app.services.speculative_support import (
    ENGINE_SUPPORT,
    METHOD_LABELS,
    assess,
    parse_version,
)
from app.services.speculative_validation import check_request
from app.services.worker_status import dispatch_options

router = APIRouter(prefix="/speculative-decoding", tags=["speculative decoding"])

DETECTION_TIMEOUT_SECONDS = 60
MAX_VERSION_LENGTH = 50


@router.get("/capabilities", response_model=ApiEnvelope[SpeculativeCapabilityRead])
async def get_capabilities(
    engine_type: EngineType = Query(...),
    engine_version: str | None = Query(default=None, max_length=MAX_VERSION_LENGTH),
    architecture: str | None = Query(default=None, max_length=255),
) -> ApiEnvelope[SpeculativeCapabilityRead]:
    """What the checked releases of an engine can do. Without a version, a
    method that only some of them have counts as unverified."""
    support = ENGINE_SUPPORT[engine_type]
    methods = []
    for method in SpeculativeMethod:
        result = assess(engine_type, method, architecture, engine_version)
        methods.append(
            MethodCapabilityRead(
                method=method,
                label=METHOD_LABELS[method],
                status=result.status,
                detail=". ".join(result.reasons),
            )
        )
    data = SpeculativeCapabilityRead(
        engine_type=engine_type,
        is_supported=any(m.status != CompatibilityStatus.UNSUPPORTED for m in methods),
        engine_version=engine_version,
        checked_versions=[release.label for release in support.releases],
        methods=methods,
        options=[EngineOptionRead(**vars(option)) for option in support.options],
        notes=support.notes,
        hardware=support.hardware,
        acceptance_metrics=support.acceptance_metrics,
    )
    return ApiEnvelope(success=True, data=data)


@router.post("/validate", response_model=ApiEnvelope[SpeculativeCheckRead])
async def validate_configuration(
    payload: SpeculativeCheckRequest, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[SpeculativeCheckRead]:
    """Runs the checks of a benchmark start without starting one."""
    return ApiEnvelope(success=True, data=await check_request(db, payload))


@router.post(
    "/engines/{engine_id}/detect",
    response_model=ApiEnvelope[SpeculativeDetectionRead],
    dependencies=[Depends(limit_jobs)],
)
async def detect_on_server(
    engine_id: uuid.UUID, db: AsyncSession = Depends(get_db)
) -> ApiEnvelope[SpeculativeDetectionRead]:
    """Asks the running server through the worker, and remembers the version it
    reports: what it supports depends on that."""
    options = await dispatch_options(db, engine_id)
    found = await ask_worker(
        db,
        "inference.detect_speculative",
        [str(engine_id)],
        options,
        timeout_seconds=DETECTION_TIMEOUT_SECONDS,
        label="The detection",
    )
    detection = SpeculativeDetectionRead(engine_id=engine_id, **found)
    version = detection.engine_version
    if version and len(version) <= MAX_VERSION_LENGTH and parse_version(version):
        await crud.set_engine_version(db, engine_id, version)
    return ApiEnvelope(success=True, data=detection)
