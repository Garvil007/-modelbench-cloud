"""Finds runs that nobody works on, so they do not stay unfinished forever.

While a worker executes a run, a thread in that process renews a short lease in
Redis. A run that is marked as running without a lease has lost its worker. A
run that is marked as queued without a message in the queue will never start.

Runs that save their progress go back to the queue and continue where they
stopped. A single benchmark cannot: its requests are one measurement, and half
of one combined with half of another is not. It fails and says why.
"""

import logging
import threading
from collections.abc import Callable
from typing import NamedTuple

from redis import Redis
from sqlalchemy import text
from sqlalchemy.engine import Engine

LEASE_KEY = "modelbench:run:{run_id}"
LEASE_TTL_SECONDS = 60
LEASE_INTERVAL_SECONDS = 10.0
# A run that has only just started may not have its lease yet, and one that was
# only just saved may not have its message yet.
START_GRACE_SECONDS = 60
# A run that kills its worker, e.g. by using up the memory, would do it again.
MAX_ATTEMPTS = 3
# Starting older ones by themselves would surprise more than it would help.
MAX_QUEUED_HOURS = 24

LOST_MESSAGE = "The worker stopped before this run finished. Start it again."
GIVEN_UP_MESSAGE = (
    f"The worker stopped {MAX_ATTEMPTS} times before this run finished, so it was not continued."
)
NEVER_STARTED_MESSAGE = "This run got lost in the queue and never started. Start it again."

# Kombu keeps the messages that a worker has fetched but not started here.
UNACKED_KEY = "unacked"

_IS_RUNNING = "status IN ('initializing', 'running')"
_STEP_PARENTS = {
    "load_test_id": "load_tests",
    "quantization_comparison_id": "quantization_comparisons",
}

logger = logging.getLogger(__name__)


class _Kind(NamedTuple):
    task: str
    table: str
    can_resume: bool
    engines: str = "r.inference_engine_id"
    # Steps of a sweep follow their parent, so they are not runs of their own.
    condition: str = "true"


_KINDS = (
    _Kind(
        "benchmarks.run",
        "benchmark_jobs",
        can_resume=False,
        condition="r.load_test_id IS NULL AND r.quantization_comparison_id IS NULL",
    ),
    _Kind("load_tests.run", "load_tests", can_resume=True),
    _Kind("quantization.run", "quantization_comparisons", can_resume=True),
    _Kind(
        "evaluations.run",
        "evaluation_runs",
        can_resume=True,
        engines="r.inference_engine_id, r.judge_engine_id",
    ),
)
RUN_TASKS = frozenset(kind.task for kind in _KINDS)


class _Run(NamedTuple):
    kind: _Kind
    run_id: str
    attempt: int
    queue: str
    is_too_old: bool


# Task name, run id, queue.
SendRun = Callable[[str, str, str], None]


class RunLease:
    """Keeps the lease of one run alive from `start` to `stop`."""

    def __init__(self, redis: Redis, run_id: str) -> None:
        self._redis = redis
        self._key = LEASE_KEY.format(run_id=run_id)
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._renew, name="run-lease", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """The lease is left to expire: the run's last status is already saved."""
        self._stopped.set()

    def _renew(self) -> None:
        while True:
            try:
                self._redis.set(self._key, "1", ex=LEASE_TTL_SECONDS)
            except Exception as exc:
                logger.warning("Could not renew a run lease (%s)", type(exc).__name__)
            if self._stopped.wait(LEASE_INTERVAL_SECONDS):
                return


class LostRunFinder:
    """Acts on a run after two checks in a row that found it lost, so that a
    restart of Redis, which loses every lease for a moment, does not disturb
    healthy runs. Several workers may do this at once: every change depends on
    the status it was based on, and a run that is sent twice starts once."""

    def __init__(self, redis: Redis, engine: Engine, send: SendRun) -> None:
        self._redis = redis
        self._engine = engine
        self._send = send
        self._suspects: frozenset[_Run] = frozenset()

    def check(self) -> None:
        without_lease = self._without_lease()
        never_started = self._without_message()
        for run in without_lease & self._suspects:
            self._recover(run)
        for run in never_started & self._suspects:
            self._start(run)
        self._suspects = without_lease | never_started
        self._close_steps()

    def _select(self, condition: str) -> list[_Run]:
        with self._engine.connect() as conn:
            return [
                _Run(kind, str(row.id), row.attempt, row.queue, row.is_too_old)
                for kind in _KINDS
                for row in conn.execute(
                    text(
                        "SELECT r.id, r.attempt, "  # noqa: S608
                        f"r.created_at < now() - interval '{MAX_QUEUED_HOURS} hours' "
                        "AND r.attempt = 0 AS is_too_old, "
                        "CASE WHEN EXISTS (SELECT 1 FROM inference_engines e WHERE "
                        f"e.device LIKE 'cuda%' AND e.id IN ({kind.engines})) "
                        "THEN 'gpu' ELSE 'celery' END AS queue "
                        f"FROM {kind.table} r WHERE {kind.condition} AND {condition}"
                    )
                )
            ]

    def _without_lease(self) -> frozenset[_Run]:
        running = self._select(
            f"r.{_IS_RUNNING} AND r.started_at < now() - interval '{START_GRACE_SECONDS} seconds'"
        )
        return frozenset(
            run for run in running if not self._redis.exists(LEASE_KEY.format(run_id=run.run_id))
        )

    def _without_message(self) -> frozenset[_Run]:
        waiting = self._select(
            "r.status = 'queued' AND "
            f"r.updated_at < now() - interval '{START_GRACE_SECONDS} seconds'"
        )
        if not waiting:
            return frozenset()
        # The run's id is the task id, which is readable in every message.
        messages = list(self._redis.hvals(UNACKED_KEY))
        for queue in {run.queue for run in waiting}:
            messages += self._redis.lrange(queue, 0, -1)
        return frozenset(
            run for run in waiting if not any(run.run_id.encode() in raw for raw in messages)
        )

    def _recover(self, run: _Run) -> None:
        logger.warning("Run %s in %s has lost its worker", run.run_id, run.kind.table)
        if not run.kind.can_resume:
            self._fail(run, _IS_RUNNING, LOST_MESSAGE)
        elif run.attempt >= MAX_ATTEMPTS:
            self._fail(run, _IS_RUNNING, GIVEN_UP_MESSAGE)
        elif self._update(run, _IS_RUNNING, "status = 'queued'"):
            # If this fails, the run is found again as one without a message.
            self._send(run.kind.task, run.run_id, run.queue)

    def _start(self, run: _Run) -> None:
        logger.warning("Run %s in %s has no message in the queue", run.run_id, run.kind.table)
        if run.is_too_old:
            self._fail(run, "status = 'queued'", NEVER_STARTED_MESSAGE)
        elif self._update(run, "status = 'queued'", "status = 'queued'"):
            self._send(run.kind.task, run.run_id, run.queue)

    def _fail(self, run: _Run, condition: str, message: str) -> None:
        change = "status = 'failed', error_message = :message, completed_at = now()"
        self._update(run, condition, change, message=message)

    def _update(self, run: _Run, condition: str, change: str, **values: str) -> bool:
        """The condition is part of the UPDATE, so a run that was finished,
        cancelled or taken over in the meantime stays as it is."""
        with self._engine.begin() as conn:
            result = conn.execute(
                text(
                    f"UPDATE {run.kind.table} SET {change}, updated_at = now() "  # noqa: S608
                    f"WHERE id = :id AND attempt = :attempt AND {condition}"
                ),
                {**values, "id": run.run_id, "attempt": run.attempt},
            )
        return result.rowcount == 1

    def _close_steps(self) -> None:
        """A step left open by a sweep that ended a while ago ends the same way."""
        with self._engine.begin() as conn:
            for column, parents in _STEP_PARENTS.items():
                conn.execute(
                    text(
                        "UPDATE benchmark_jobs AS step SET status = parent.status, "  # noqa: S608
                        "error_message = parent.error_message, completed_at = now() "
                        f"FROM {parents} AS parent WHERE step.{column} = parent.id "
                        "AND step.status IN ('initializing', 'running') "
                        "AND parent.status IN ('failed', 'cancelled') AND parent.completed_at "
                        f"< now() - interval '{START_GRACE_SECONDS} seconds'"
                    )
                )
