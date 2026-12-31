"""The real worker, but it notices a lost run after seconds, not minutes."""

import sys

from app.services import lost_runs, reporter

lost_runs.LEASE_TTL_SECONDS = 3
lost_runs.LEASE_INTERVAL_SECONDS = 0.5
lost_runs.START_GRACE_SECONDS = 2
reporter.LOST_RUN_INTERVAL_SECONDS = 1.0
reporter.MAX_HEARTBEAT_INTERVAL_SECONDS = 0.5

from app.celery_app import celery_app  # noqa: E402

if __name__ == "__main__":
    # The default pool forks, which Windows cannot.
    pool = "solo" if sys.platform == "win32" else "prefork"
    celery_app.worker_main(["worker", f"--pool={pool}", "--concurrency=1", "--loglevel=INFO"])
