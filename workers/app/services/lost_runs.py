"""Finds runs whose worker died, so they do not stay "running" forever.

While a worker executes a run, a thread in that process renews a short lease in
Redis. A run that is marked as running without a lease has nobody working on it.
"""

import logging
import threading

from redis import Redis
from sqlalchemy import text
from sqlalchemy.engine import Engine

LEASE_KEY = "modelbench:run:{run_id}"
LEASE_TTL_SECONDS = 60
LEASE_INTERVAL_SECONDS = 10.0
# A run that has only just started may not have its lease yet.
START_GRACE_SECONDS = 60

RUN_TASKS = frozenset({"benchmarks.run", "load_tests.run", "quantization.run", "evaluations.run"})
LOST_MESSAGE = "The worker stopped before this run finished. Start it again."

_IS_LOST = (
    "status IN ('initializing', 'running') "
    f"AND started_at < now() - interval '{START_GRACE_SECONDS} seconds'"
)
# The rows that a task was started for. Steps of a sweep follow their parent.
_RUN_TABLES = {
    "benchmark_jobs": f"{_IS_LOST} AND load_test_id IS NULL AND quantization_comparison_id IS NULL",
    "load_tests": _IS_LOST,
    "quantization_comparisons": _IS_LOST,
    "evaluation_runs": _IS_LOST,
}
_STEP_PARENTS = {
    "load_test_id": "load_tests",
    "quantization_comparison_id": "quantization_comparisons",
}

logger = logging.getLogger(__name__)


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
    """Fails a run after two checks in a row without a lease, so that a restart
    of Redis, which loses every lease for a moment, does not fail healthy runs."""

    def __init__(self, redis: Redis, engine: Engine) -> None:
        self._redis = redis
        self._engine = engine
        self._suspects: frozenset[tuple[str, str]] = frozenset()

    def check(self) -> None:
        without_lease = frozenset(
            (table, run_id)
            for table, run_id in self._unfinished()
            if not self._redis.exists(LEASE_KEY.format(run_id=run_id))
        )
        for table, run_id in without_lease & self._suspects:
            self._fail(table, run_id)
        self._suspects = without_lease
        self._close_steps()

    def _unfinished(self) -> list[tuple[str, str]]:
        with self._engine.connect() as conn:
            return [
                (table, str(run_id))
                for table, condition in _RUN_TABLES.items()
                for run_id in conn.execute(
                    text(f"SELECT id FROM {table} WHERE {condition}")  # noqa: S608
                ).scalars()
            ]

    def _fail(self, table: str, run_id: str) -> None:
        logger.warning("Run %s in %s has no worker any more", run_id, table)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    f"UPDATE {table} SET status = 'failed', error_message = :message, "  # noqa: S608
                    f"completed_at = now() WHERE id = :id AND {_IS_LOST}"
                ),
                {"message": LOST_MESSAGE, "id": run_id},
            )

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
