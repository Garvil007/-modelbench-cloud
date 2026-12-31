"""Needs a migrated database and is skipped when there isn't one."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from app.celery_app import _hold_lease, _release_lease
from app.db import engine
from app.services import lost_runs
from app.services.lost_runs import (
    GIVEN_UP_MESSAGE,
    LEASE_KEY,
    LOST_MESSAGE,
    MAX_ATTEMPTS,
    NEVER_STARTED_MESSAGE,
    LostRunFinder,
    RunLease,
)
from tests.conftest import FakeRedis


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


@pytest.fixture
def sent() -> list[tuple[str, str, str]]:
    return []


@pytest.fixture
def finder(redis: FakeRedis, sent: list) -> LostRunFinder:
    return LostRunFinder(redis, engine, lambda *run: sent.append(run))  # type: ignore[arg-type]


def _check_twice(finder: LostRunFinder) -> None:
    finder.check()
    finder.check()


def test_a_benchmark_without_a_worker_fails_on_the_second_check(
    add: Callable[..., str], finder: LostRunFinder, sent: list
) -> None:
    """Its requests are one measurement, so it cannot continue halfway."""
    run_id = add("benchmark_jobs")

    finder.check()
    assert _read("benchmark_jobs", run_id)[0] == "running"
    finder.check()

    assert _read("benchmark_jobs", run_id) == ("failed", LOST_MESSAGE, True)
    assert sent == []


@pytest.mark.parametrize(
    ("table", "task"),
    [("load_tests", "load_tests.run"), ("quantization_comparisons", "quantization.run")],
)
def test_a_sweep_without_a_worker_goes_back_to_the_queue_once(
    add: Callable[..., str], finder: LostRunFinder, sent: list, table: str, task: str
) -> None:
    run_id = add(table, attempt=1)

    _check_twice(finder)
    finder.check()

    assert _read(table, run_id) == ("queued", None, False)
    assert sent == [(task, run_id, "celery")]


def test_a_gpu_run_goes_back_to_the_gpu_queue(
    add: Callable[..., str], finder: LostRunFinder, sent: list
) -> None:
    run_id = add("load_tests", attempt=1)
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE inference_engines SET device = 'cuda:0' WHERE id = "
                "(SELECT inference_engine_id FROM load_tests WHERE id = :id)"
            ),
            {"id": run_id},
        )

    _check_twice(finder)

    assert sent == [("load_tests.run", run_id, "gpu")]


def test_a_run_that_keeps_killing_its_worker_is_given_up(
    add: Callable[..., str], finder: LostRunFinder, sent: list
) -> None:
    run_id = add("load_tests", attempt=MAX_ATTEMPTS)

    _check_twice(finder)

    assert _read("load_tests", run_id) == ("failed", GIVEN_UP_MESSAGE, True)
    assert sent == []


def test_a_cancellation_between_the_checks_wins(
    add: Callable[..., str], finder: LostRunFinder, sent: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = add("load_tests", attempt=1)
    recover = finder._recover

    def cancel_first(run) -> None:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE load_tests SET status = 'cancelled' WHERE id = :id"), {"id": run_id}
            )
        recover(run)

    monkeypatch.setattr(finder, "_recover", cancel_first)
    _check_twice(finder)

    assert _read("load_tests", run_id)[0] == "cancelled"
    assert sent == []


def _set_waiting_since(table: str, run_id: str, interval: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                f"UPDATE {table} SET created_at = now() - interval '{interval}', "
                f"updated_at = now() - interval '{interval}' WHERE id = :id"
            ),
            {"id": run_id},
        )


def test_a_queued_run_whose_message_is_gone_is_sent_again(
    add: Callable[..., str], finder: LostRunFinder, sent: list
) -> None:
    """Redis without persistence forgets its queues when it restarts."""
    run_id = add("benchmark_jobs", status="queued")
    _set_waiting_since("benchmark_jobs", run_id, "5 minutes")

    _check_twice(finder)
    finder.check()

    assert _read("benchmark_jobs", run_id)[0] == "queued"
    assert sent == [("benchmarks.run", run_id, "celery")]


@pytest.mark.parametrize("place", ["queue", "unacked"])
def test_a_queued_run_that_waits_its_turn_is_not_sent_again(
    add: Callable[..., str], finder: LostRunFinder, redis: FakeRedis, sent: list, place: str
) -> None:
    run_id = add("benchmark_jobs", status="queued")
    _set_waiting_since("benchmark_jobs", run_id, "5 minutes")
    message = f'{{"headers": {{"id": "{run_id}"}}}}'.encode()
    if place == "queue":
        redis.queues["celery"] = [message]
    else:
        redis.unacked = [message]

    _check_twice(finder)

    assert sent == []


def test_a_run_lost_in_the_queue_long_ago_fails_instead(
    add: Callable[..., str], finder: LostRunFinder, sent: list
) -> None:
    run_id = add("benchmark_jobs", status="queued")
    _set_waiting_since("benchmark_jobs", run_id, "3 days")

    _check_twice(finder)

    assert _read("benchmark_jobs", run_id) == ("failed", NEVER_STARTED_MESSAGE, True)
    assert sent == []


def test_healthy_new_and_queued_runs_are_left_alone(
    add: Callable[..., str], redis: FakeRedis, finder: LostRunFinder, sent: list
) -> None:
    healthy, new, queued = (
        add("benchmark_jobs"),
        add("benchmark_jobs", age=5),
        add("benchmark_jobs", status="queued"),
    )
    redis.keys.add(LEASE_KEY.format(run_id=healthy))

    _check_twice(finder)

    states = [_read("benchmark_jobs", i)[0] for i in (healthy, new, queued)]
    assert states == ["running", "running", "queued"]
    assert sent == []


def test_a_lease_that_returns_clears_the_suspicion(
    add: Callable[..., str], redis: FakeRedis, finder: LostRunFinder
) -> None:
    run_id = add("benchmark_jobs")
    key = LEASE_KEY.format(run_id=run_id)

    finder.check()
    redis.keys.add(key)
    finder.check()
    redis.keys.remove(key)
    finder.check()

    assert _read("benchmark_jobs", run_id)[0] == "running"


def test_the_open_step_of_a_cancelled_load_test_is_closed(
    add: Callable[..., str], finder: LostRunFinder
) -> None:
    parent = add("load_tests", status="cancelled")
    step = add("benchmark_jobs", load_test_id=parent)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE load_tests SET completed_at = now() - interval '5 minutes' WHERE id = :i"),
            {"i": parent},
        )

    finder.check()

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
