import asyncio
import logging
import uuid

from sqlalchemy import text

from app.benchmark import run_benchmark
from app.celery_app import celery_app
from app.db import engine
from app.engines.types import EngineConfig, ModelInfo
from app.services.run_claims import RunClaim, claim_run
from app.tasks.benchmarks import (
    _load_engine_row,
    _now,
    describe_error,
    save_benchmark_result,
    set_job_progress,
    set_job_status,
)
from app.tasks.inference import build_engine_config

logger = logging.getLogger(__name__)


def _load_load_test_row(load_test_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM load_tests WHERE id = :id"), {"id": load_test_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _take_over_levels(load_test_id: str) -> set[int]:
    """The levels that an earlier worker finished. Removes the one it was
    working on: part of a level is not comparable with a whole one, so it is
    measured again from the start."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "DELETE FROM benchmark_jobs WHERE load_test_id = :id "
                "AND status NOT IN ('completed', 'failed', 'cancelled')"
            ),
            {"id": load_test_id},
        )
        return set(
            conn.execute(
                text("SELECT concurrency FROM benchmark_jobs WHERE load_test_id = :id"),
                {"id": load_test_id},
            ).scalars()
        )


def _create_child_job(claim: RunClaim, load_test: dict, concurrency: int) -> str | None:
    """Creates one benchmark_jobs row for a single concurrency level of a
    load test sweep, bypassing the ORM (this worker only has a sync engine)
    but filling every NOT NULL column the schema requires. Returns None if the
    load test no longer belongs to this worker."""
    job_id = str(uuid.uuid4())
    now = _now()
    with engine.begin() as conn:
        if not claim.lock(conn):
            return None
        conn.execute(
            text(
                """
                INSERT INTO benchmark_jobs (
                    id, created_at, updated_at, model_id, inference_engine_id, load_test_id,
                    batch_size, concurrency, input_tokens, output_tokens, num_requests,
                    max_output_tokens, temperature, prompt_dataset, completed_requests,
                    status, started_at
                ) VALUES (
                    :id, :now, :now, :model_id, :engine_id, :load_test_id,
                    1, :concurrency, :input_tokens, :output_tokens, :num_requests,
                    :max_output_tokens, :temperature, :prompt_dataset, 0,
                    'running', :now
                )
                """
            ),
            {
                "id": job_id,
                "now": now,
                "model_id": load_test["model_id"],
                "engine_id": load_test["inference_engine_id"],
                "load_test_id": load_test["id"],
                "concurrency": concurrency,
                "input_tokens": load_test["input_tokens"],
                "output_tokens": load_test["output_tokens"],
                "num_requests": load_test["num_requests"],
                "max_output_tokens": load_test["max_output_tokens"],
                "temperature": load_test["temperature"],
                "prompt_dataset": load_test["prompt_dataset"],
            },
        )
    return job_id


def _run_level(
    claim: RunClaim, load_test: dict, engine_config: EngineConfig, concurrency: int
) -> bool:
    """Measures one level. Returns whether the sweep can go on."""
    job_id = _create_child_job(claim, load_test, concurrency)
    if job_id is None:
        return False
    models: list[ModelInfo] = []
    try:
        observations, duration_seconds, resource_usage = asyncio.run(
            run_benchmark(
                engine_config,
                prompt_dataset=load_test["prompt_dataset"],
                input_tokens=load_test["input_tokens"],
                max_output_tokens=load_test["max_output_tokens"],
                temperature=load_test["temperature"],
                num_requests=load_test["num_requests"],
                concurrency=concurrency,
                on_ready=models.append,
                on_progress=lambda completed: set_job_progress(job_id, completed),
                should_cancel=lambda: not claim.is_active(),
            )
        )
    except Exception as exc:
        logger.exception("Level %d of load test %s failed", concurrency, claim.run_id)
        message = describe_error(exc)
        set_job_status(job_id, "failed", error_message=message, completed_at=_now())
        claim.update(status="failed", error_message=message, completed_at=_now())
        return False

    if not claim.is_active():
        set_job_status(job_id, "cancelled", completed_at=_now())
        return False
    save_benchmark_result(
        job_id, observations, duration_seconds, engine_config, resource_usage, *models
    )
    return True


@celery_app.task(name="load_tests.run", bind=True)
def run_load_test(self, load_test_id: str) -> None:
    """Runs the same workload across each configured concurrency level in
    turn, so throughput, latency and error rate can be compared across
    them. Each level is a real, independently measured benchmark run (via
    the same run_benchmark used for a single job) -- never a fabricated or
    extrapolated number. Stopping safely means: requests in flight finish,
    the interrupted level is marked cancelled (a partial level is not
    comparable), and finished levels keep their results. If the worker dies,
    another one continues after the last finished level.
    """
    claim = claim_run("load_tests", load_test_id)
    if claim is None:
        return
    load_test = _load_load_test_row(load_test_id)
    engine_row = _load_engine_row(str(load_test["inference_engine_id"])) if load_test else None
    try:
        if load_test is None or engine_row is None:
            raise LookupError("Inference engine not found")
        engine_config = build_engine_config(engine_row)
        finished = _take_over_levels(load_test_id)
    except Exception as exc:
        logger.exception("Load test %s could not start", load_test_id)
        claim.update(status="failed", error_message=describe_error(exc), completed_at=_now())
        return

    for concurrency in load_test["concurrency_levels"]:
        if concurrency in finished:
            continue
        if not claim.update(current_concurrency=concurrency):
            return
        if not _run_level(claim, load_test, engine_config, concurrency):
            return
    claim.update(status="completed", current_concurrency=None, completed_at=_now())
