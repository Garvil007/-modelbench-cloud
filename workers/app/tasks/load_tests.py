import asyncio
import uuid
from datetime import UTC, datetime

from sqlalchemy import text

from app.benchmark import run_benchmark
from app.celery_app import celery_app
from app.db import engine
from app.engines.types import EngineNotAvailableError
from app.tasks.benchmarks import save_benchmark_result, set_job_progress, set_job_status
from app.tasks.inference import build_engine_config


def _now() -> datetime:
    return datetime.now(UTC)


def _load_load_test_row(load_test_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM load_tests WHERE id = :id"), {"id": load_test_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _load_engine_row(engine_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM inference_engines WHERE id = :id"), {"id": engine_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _current_load_test_status(load_test_id: str) -> str | None:
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT status FROM load_tests WHERE id = :id"), {"id": load_test_id}
        ).scalar_one_or_none()


def _set_load_test(load_test_id: str, status: str, **extra_cols: object) -> None:
    assignments = ", ".join([f"{col} = :{col}" for col in extra_cols])
    sep = ", " if assignments else ""
    with engine.begin() as conn:
        # Never overwrites a cancellation that landed while the test was working.
        conn.execute(
            text(
                f"UPDATE load_tests SET status = :status{sep}{assignments} "
                "WHERE id = :id AND (status <> 'cancelled' OR :is_cancelling)"
            ),
            {
                "status": status,
                "id": load_test_id,
                "is_cancelling": status == "cancelled",
                **extra_cols,
            },
        )


def _create_child_job(load_test: dict, concurrency: int) -> str:
    """Creates one benchmark_jobs row for a single concurrency level of a
    load test sweep, bypassing the ORM (this worker only has a sync engine)
    but filling every NOT NULL column the schema requires."""
    job_id = str(uuid.uuid4())
    now = _now()
    with engine.begin() as conn:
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


@celery_app.task(name="load_tests.run", bind=True)
def run_load_test(self, load_test_id: str) -> None:
    """Runs the same workload across each configured concurrency level in
    turn, so throughput, latency and error rate can be compared across
    them. Each level is a real, independently measured benchmark run (via
    the same run_benchmark used for a single job) -- never a fabricated or
    extrapolated number. Stopping safely means: requests in flight finish,
    the interrupted level is marked cancelled (a partial level is not
    comparable), and finished levels keep their results.
    """
    load_test = _load_load_test_row(load_test_id)
    if load_test is None or load_test["status"] == "cancelled":
        return

    engine_row = _load_engine_row(str(load_test["inference_engine_id"]))
    if engine_row is None:
        _set_load_test(
            load_test_id, "failed", error_message="Inference engine not found", completed_at=_now()
        )
        return

    try:
        engine_config = build_engine_config(engine_row)
    except EngineNotAvailableError as exc:
        _set_load_test(load_test_id, "failed", error_message=str(exc), completed_at=_now())
        return
    _set_load_test(load_test_id, "running", started_at=_now())

    for concurrency in load_test["concurrency_levels"]:
        if _current_load_test_status(load_test_id) == "cancelled":
            _set_load_test(load_test_id, "cancelled", completed_at=_now())
            return

        _set_load_test(load_test_id, "running", current_concurrency=concurrency)
        job_id = _create_child_job(load_test, concurrency)

        def should_cancel(lt_id: str = load_test_id) -> bool:
            return _current_load_test_status(lt_id) == "cancelled"

        def on_progress(completed: int, j_id: str = job_id) -> None:
            set_job_progress(j_id, completed)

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
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )
            )
        except Exception as exc:
            message = str(exc)[:1000]
            set_job_status(job_id, "failed", error_message=message, completed_at=_now())
            _set_load_test(load_test_id, "failed", error_message=message, completed_at=_now())
            return

        if should_cancel():
            set_job_status(job_id, "cancelled", completed_at=_now())
            _set_load_test(load_test_id, "cancelled", completed_at=_now())
            return

        save_benchmark_result(job_id, observations, duration_seconds, engine_config, resource_usage)

    _set_load_test(load_test_id, "completed", current_concurrency=None, completed_at=_now())
