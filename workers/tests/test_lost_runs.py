"""Needs a migrated database and is skipped when there isn't one."""

import uuid
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from app.celery_app import _hold_lease, _release_lease
from app.db import engine
from app.services import lost_runs
from app.services.lost_runs import LEASE_KEY, LOST_MESSAGE, LostRunFinder, RunLease


class FakeRedis:
    def __init__(self) -> None:
        self.keys: set[str] = set()

    def set(self, key: str, value: str, ex: int) -> None:
        self.keys.add(key)

    def exists(self, key: str) -> int:
        return int(key in self.keys)


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


def _has_database() -> bool:
    try:
        return inspect(engine).has_table("benchmark_jobs")
    except OperationalError:
        return False


@pytest.fixture
def add() -> Callable[..., str]:
    """Inserts rows that satisfy the schema and removes them afterwards."""
    if not _has_database():
        pytest.skip("needs a migrated database")
    ids = {"model": str(uuid.uuid4()), "engine": str(uuid.uuid4())}
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO models (id, name, provider, source, created_at, updated_at) "
                "VALUES (:model, :model, 'test', 'manual', now(), now())"
            ),
            ids,
        )
        conn.execute(
            text(
                "INSERT INTO inference_engines (id, name, engine_type, dtype, device, "
                "timeout_seconds, max_retries, is_active, is_demo, created_at, updated_at) VALUES "
                "(:engine, :engine, 'vllm', 'auto', 'auto', 1, 0, true, false, now(), now())"
            ),
            ids,
        )

    def insert(table: str, status: str = "running", age: int = 600, **extra: object) -> str:
        row_id = str(uuid.uuid4())
        if table == "load_tests":
            extra = {"concurrency_levels": "[1]", **extra}
        else:
            extra = {"batch_size": 1, "concurrency": 1, "completed_requests": 0, **extra}
        columns = "".join(f", {name}" for name in extra)
        values = "".join(f", :{name}" for name in extra)
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"INSERT INTO {table} (id, model_id, inference_engine_id, input_tokens, "
                    "output_tokens, num_requests, max_output_tokens, temperature, prompt_dataset, "
                    f"status, created_at, updated_at, started_at{columns}) VALUES (:id, :model, "
                    ":engine, 1, 1, 1, 1, 0, 'general', :status, now(), now(), "
                    f"now() - make_interval(secs => :age){values})"
                ),
                {**ids, "id": row_id, "status": status, "age": age, **extra},
            )
        return row_id

    yield insert

    with engine.begin() as conn:
        for table in ("benchmark_jobs", "load_tests"):
            conn.execute(text(f"DELETE FROM {table} WHERE model_id = :model"), ids)
        conn.execute(text("DELETE FROM inference_engines WHERE id = :engine"), ids)
        conn.execute(text("DELETE FROM models WHERE id = :model"), ids)


def _read(table: str, row_id: str) -> tuple:
    with engine.connect() as conn:
        return tuple(
            conn.execute(
                text(
                    f"SELECT status, error_message, completed_at IS NOT NULL FROM {table} "
                    "WHERE id = :id"
                ),
                {"id": row_id},
            ).one()
        )


@pytest.mark.parametrize("table", ["benchmark_jobs", "load_tests"])
def test_a_run_without_a_worker_fails_on_the_second_check(
    add: Callable[..., str], redis: FakeRedis, table: str
) -> None:
    run_id = add(table)
    finder = LostRunFinder(redis, engine)

    finder.check()
    assert _read(table, run_id)[0] == "running"
    finder.check()

    assert _read(table, run_id) == ("failed", LOST_MESSAGE, True)


def test_healthy_new_and_queued_runs_are_left_alone(
    add: Callable[..., str], redis: FakeRedis
) -> None:
    healthy, new, queued = (
        add("benchmark_jobs"),
        add("benchmark_jobs", age=5),
        add("benchmark_jobs", status="queued"),
    )
    redis.keys.add(LEASE_KEY.format(run_id=healthy))
    finder = LostRunFinder(redis, engine)

    finder.check()
    finder.check()

    states = [_read("benchmark_jobs", i)[0] for i in (healthy, new, queued)]
    assert states == ["running", "running", "queued"]


def test_a_lease_that_returns_clears_the_suspicion(
    add: Callable[..., str], redis: FakeRedis
) -> None:
    run_id = add("benchmark_jobs")
    key = LEASE_KEY.format(run_id=run_id)
    finder = LostRunFinder(redis, engine)

    finder.check()
    redis.keys.add(key)
    finder.check()
    redis.keys.remove(key)
    finder.check()

    assert _read("benchmark_jobs", run_id)[0] == "running"


def test_the_open_step_of_a_cancelled_load_test_is_closed(
    add: Callable[..., str], redis: FakeRedis
) -> None:
    parent = add("load_tests", status="cancelled")
    step = add("benchmark_jobs", load_test_id=parent)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE load_tests SET completed_at = now() - interval '5 minutes' WHERE id = :i"),
            {"i": parent},
        )

    LostRunFinder(redis, engine).check()

    assert _read("benchmark_jobs", step)[0] == "cancelled"


def test_only_runs_hold_a_lease(monkeypatch: pytest.MonkeyPatch, redis: FakeRedis) -> None:
    started: list[str] = []
    monkeypatch.setattr(RunLease, "start", lambda self: started.append(self._key))
    for name in ("benchmarks.run", "inference.generate"):
        task = SimpleNamespace(name=name, request=SimpleNamespace())
        _hold_lease(sender=task, task=task, args=("some-id",))
        _release_lease(sender=task, task=task)

    assert started == [LEASE_KEY.format(run_id="some-id")]


def test_the_lease_survives_a_redis_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lost_runs, "LEASE_INTERVAL_SECONDS", 0.01)
    attempts: list[str] = []

    def flaky(key: str, value: str, ex: int) -> None:
        attempts.append(key)
        if len(attempts) == 1:
            raise ConnectionError("redis is down")

    lease = RunLease(SimpleNamespace(set=flaky), "a")  # type: ignore[arg-type]
    lease.start()
    lease._thread.join(timeout=0.3)
    lease.stop()
    lease._thread.join(timeout=2)

    assert len(attempts) > 1
