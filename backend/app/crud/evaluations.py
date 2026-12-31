import uuid

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import Select, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.crud.crud import get_inference_engine, get_model
from app.models.enums import (
    SUPPORTED_QUANTIZATION_BY_ENGINE,
    TERMINAL_STATUSES,
    JobStatus,
)
from app.models.evaluation_tables import (
    EvaluationDataset,
    EvaluationExample,
    EvaluationResponse,
    EvaluationRun,
)
from app.schemas.evaluations import EvaluationDatasetCreate, EvaluationRunCreate
from app.services.evaluation_comparison import ExamplePair
from app.services.evaluation_dataset import parse_jsonl


async def create_dataset(db: AsyncSession, payload: EvaluationDatasetCreate) -> EvaluationDataset:
    # A large file takes seconds, during which no other request could be answered.
    parsed = await run_in_threadpool(parse_jsonl, payload.jsonl)
    dataset = EvaluationDataset(
        id=uuid.uuid4(),
        name=payload.name.strip(),
        description=payload.description,
        content_sha256=parsed.sha256,
        example_count=len(parsed.examples),
        expected_output_count=sum(e.expected_output is not None for e in parsed.examples),
        reference_answer_count=sum(e.reference_answer is not None for e in parsed.examples),
        structured_count=sum(e.expects_structure for e in parsed.examples),
    )
    db.add(dataset)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(
            f"A dataset named '{payload.name.strip()}' already exists. Datasets can't be "
            "edited, so save a changed version under a new name."
        ) from exc
    db.add_all(
        EvaluationExample(
            dataset_id=dataset.id,
            position=position,
            prompt=example.prompt,
            expected_output=example.expected_output,
            reference_answer=example.reference_answer,
            example_metadata=example.metadata,
        )
        for position, example in enumerate(parsed.examples)
    )
    await db.commit()
    await db.refresh(dataset)
    return dataset


async def list_datasets(db: AsyncSession, skip: int, limit: int) -> list[EvaluationDataset]:
    result = await db.execute(
        select(EvaluationDataset)
        .order_by(EvaluationDataset.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all())


async def get_dataset(db: AsyncSession, dataset_id: uuid.UUID) -> EvaluationDataset:
    dataset = await db.get(EvaluationDataset, dataset_id)
    if dataset is None:
        raise NotFoundError(f"Evaluation dataset {dataset_id} not found")
    return dataset


async def list_examples(
    db: AsyncSession, dataset_id: uuid.UUID, skip: int, limit: int
) -> tuple[list[EvaluationExample], int]:
    dataset = await get_dataset(db, dataset_id)
    result = await db.execute(
        select(EvaluationExample)
        .where(EvaluationExample.dataset_id == dataset_id)
        .order_by(EvaluationExample.position)
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all()), dataset.example_count


async def delete_dataset(db: AsyncSession, dataset_id: uuid.UUID) -> None:
    dataset = await get_dataset(db, dataset_id)
    await db.delete(dataset)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError("This dataset is used by evaluation runs and can't be deleted") from exc


def _require_comparable(baseline: EvaluationRun, dataset_id: uuid.UUID) -> None:
    if baseline.dataset_id != dataset_id:
        raise InvalidInputError("The baseline run used a different dataset")
    if baseline.status != JobStatus.COMPLETED:
        raise InvalidInputError("The baseline run is not completed")


async def create_run(db: AsyncSession, payload: EvaluationRunCreate) -> EvaluationRun:
    await get_model(db, payload.model_id)
    engine = await get_inference_engine(db, payload.inference_engine_id)
    dataset = await get_dataset(db, payload.dataset_id)
    if payload.judge_engine_id is not None:
        await get_inference_engine(db, payload.judge_engine_id)
    if payload.baseline_run_id is not None:
        _require_comparable(await get_run(db, payload.baseline_run_id), dataset.id)
    if (
        payload.quantization is not None
        and payload.quantization not in SUPPORTED_QUANTIZATION_BY_ENGINE[engine.engine_type]
    ):
        raise InvalidInputError(
            f"The {engine.engine_type.value} engine does not support "
            f"'{payload.quantization.value}' quantization"
        )

    data = payload.model_dump(exclude={"quantization"})
    run = EvaluationRun(
        **data,
        quantization=payload.quantization.value if payload.quantization else None,
        total_examples=dataset.example_count,
        # Queued before dispatch: updating afterwards could overwrite "running".
        status=JobStatus.QUEUED,
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)
    return run


async def list_runs(
    db: AsyncSession, skip: int, limit: int, dataset_id: uuid.UUID | None
) -> list[EvaluationRun]:
    query = select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
    if dataset_id is not None:
        query = query.where(EvaluationRun.dataset_id == dataset_id)
    result = await db.execute(query.offset(skip).limit(limit))
    return list(result.scalars().all())


async def get_run(db: AsyncSession, run_id: uuid.UUID) -> EvaluationRun:
    run = await db.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError(f"Evaluation run {run_id} not found")
    return run


async def finish_run(
    db: AsyncSession, run_id: uuid.UUID, status: JobStatus, error: str | None = None
) -> EvaluationRun:
    """Moves an unfinished run to a terminal status. The status check is part
    of the UPDATE so it can't race with the worker finishing the run."""
    run = await get_run(db, run_id)
    updated = await db.scalar(
        update(EvaluationRun)
        .where(EvaluationRun.id == run_id, EvaluationRun.status.not_in(TERMINAL_STATUSES))
        .values(status=status, error_message=error, current_phase=None, completed_at=func.now())
        .returning(EvaluationRun.id)
    )
    await db.commit()
    await db.refresh(run)
    if updated is None:
        raise ConflictError(f"Evaluation run {run_id} is already {run.status.value}")
    return run


async def _page(db: AsyncSession, query: Select, skip: int, limit: int) -> tuple[list, int]:
    total = await db.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
    rows = await db.execute(query.offset(skip).limit(limit))
    return list(rows.all()), total or 0


async def list_responses(
    db: AsyncSession, run_id: uuid.UUID, outcomes: list[str], skip: int, limit: int
) -> tuple[list, int]:
    await get_run(db, run_id)
    query = (
        select(EvaluationExample, EvaluationResponse)
        .join(EvaluationResponse, EvaluationResponse.example_id == EvaluationExample.id)
        .where(EvaluationResponse.run_id == run_id)
        .order_by(EvaluationResponse.position)
    )
    if outcomes:
        query = query.where(EvaluationResponse.outcome.in_(outcomes))
    return await _page(db, query, skip, limit)


async def get_comparable_runs(
    db: AsyncSession, run_id: uuid.UUID, baseline_run_id: uuid.UUID | None
) -> tuple[EvaluationRun, EvaluationRun]:
    run = await get_run(db, run_id)
    baseline_id = baseline_run_id or run.baseline_run_id
    if baseline_id is None:
        raise InvalidInputError("Choose a baseline run to compare against")
    if baseline_id == run.id:
        raise InvalidInputError("A run can't be its own baseline")
    if run.status != JobStatus.COMPLETED:
        raise InvalidInputError("This run is not completed")
    baseline = await get_run(db, baseline_id)
    _require_comparable(baseline, run.dataset_id)
    return run, baseline


def _metric_values(metrics: dict, latency_ms: float | None, judge: dict | None) -> dict:
    names = (
        "exact_match",
        "structured_valid",
        "rouge_l",
        "semantic_similarity",
        "consistency",
        "output_words",
    )
    raw = {name: metrics.get(name) for name in names}
    raw |= {"latency_ms": latency_ms, "judge_score": (judge or {}).get("score")}
    return {name: None if value is None else float(value) for name, value in raw.items()}


async def load_example_pairs(
    db: AsyncSession, run_id: uuid.UUID, baseline_id: uuid.UUID
) -> list[ExamplePair]:
    base = aliased(EvaluationResponse)
    current = EvaluationResponse
    rows = await db.execute(
        select(
            current.outcome,
            base.outcome,
            current.metrics,
            current.latency_ms,
            current.judge,
            base.metrics,
            base.latency_ms,
            base.judge,
            func.coalesce(current.response_text == base.response_text, False),
        )
        .join(base, base.example_id == current.example_id)
        .where(current.run_id == run_id, base.run_id == baseline_id)
        .order_by(current.position)
    )
    return [
        ExamplePair(
            outcome=row[0],
            baseline_outcome=row[1],
            values=_metric_values(*row[2:5]),
            baseline_values=_metric_values(*row[5:8]),
            identical=row[8],
        )
        for row in rows
    ]


async def list_compared_examples(
    db: AsyncSession,
    run_id: uuid.UUID,
    baseline_id: uuid.UUID,
    change: str,
    skip: int,
    limit: int,
) -> tuple[list, int]:
    base = aliased(EvaluationResponse)
    current = EvaluationResponse
    query = (
        select(EvaluationExample, current, base)
        .join(current, current.example_id == EvaluationExample.id)
        .join(base, base.example_id == EvaluationExample.id)
        .where(current.run_id == run_id, base.run_id == baseline_id)
        .order_by(current.position)
    )
    if change == "changed":
        query = query.where(current.response_text.is_distinct_from(base.response_text))
    elif change == "regressed":
        query = query.where(current.outcome == "failed", base.outcome.in_(["passed", "unscored"]))
    elif change == "fixed":
        query = query.where(current.outcome.in_(["passed", "unscored"]), base.outcome == "failed")
    elif change == "errored":
        query = query.where(current.outcome == "error", base.outcome != "error")
    return await _page(db, query, skip, limit)
