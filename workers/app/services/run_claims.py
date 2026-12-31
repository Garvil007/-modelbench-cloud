"""Makes sure that only one worker at a time works on a run.

Redis can deliver the same job twice, and a worker that was given up for dead
can still be alive. So a worker claims a run before it starts, and each claim
raises the run's `attempt`. Everything the worker writes to the run afterwards
only takes effect while the run is still running under that attempt.
"""

import logging
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.db import engine, retry_database

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunClaim:
    table: str
    run_id: str
    attempt: int

    def is_active(self) -> bool:
        """False once the run was cancelled, failed or taken over."""

        def read() -> bool:
            with engine.connect() as conn:
                return conn.execute(text(self._select()), self._key()).first() is not None

        return retry_database(read)

    def lock(self, conn: Connection) -> bool:
        """Like `is_active`, and keeps it that way until the transaction ends."""
        return conn.execute(text(f"{self._select()} FOR UPDATE"), self._key()).first() is not None

    def update(self, **columns: object) -> bool:
        """Returns whether the run still belonged to this worker."""
        assignments = ", ".join(f"{name} = :{name}" for name in columns)
        statement = text(
            f"UPDATE {self.table} SET {assignments}, updated_at = now() "  # noqa: S608
            f"WHERE {self._condition()}"
        )

        def write() -> bool:
            with engine.begin() as conn:
                return conn.execute(statement, {**columns, **self._key()}).rowcount == 1

        return retry_database(write)

    def _condition(self) -> str:
        return "id = :claim_id AND attempt = :claim_attempt AND status = 'running'"

    def _select(self) -> str:
        return f"SELECT 1 FROM {self.table} WHERE {self._condition()}"  # noqa: S608

    def _key(self) -> dict[str, object]:
        return {"claim_id": self.run_id, "claim_attempt": self.attempt}


def claim_run(table: str, run_id: str) -> RunClaim | None:
    """Starts a waiting run, or returns None if there is nothing to start: the
    run was cancelled, or another worker has it or finished it already."""
    with engine.begin() as conn:
        attempt = conn.execute(
            text(
                f"UPDATE {table} SET status = 'running', attempt = attempt + 1, "  # noqa: S608
                "started_at = COALESCE(started_at, now()), updated_at = now() "
                "WHERE id = :id AND status IN ('pending', 'queued') RETURNING attempt"
            ),
            {"id": run_id},
        ).scalar_one_or_none()
    if attempt is None:
        logger.info("Run %s in %s is not waiting to be started", run_id, table)
        return None
    return RunClaim(table, run_id, attempt)
