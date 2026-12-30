"""Reports this worker's presence and hardware while it runs.

This is a thread in the worker's main process, not a scheduled task: a task
would run on whichever worker picked it up and describe the wrong machine, and
it would wait behind a long benchmark on a worker that runs one job at a time.
"""

import logging
import threading
import time
from collections.abc import Callable

from redis import Redis

from app.core.config import WorkerSettings
from app.tasks.monitoring import sample_resources

# The API reads this key (backend/app/services/worker_status.py).
HEARTBEAT_KEY = "modelbench:worker:{queue}"
HEARTBEAT_TTL_SECONDS = 30
MAX_HEARTBEAT_INTERVAL_SECONDS = 10.0
LOST_RUN_INTERVAL_SECONDS = 30.0

logger = logging.getLogger(__name__)


class WorkerReporter:
    def __init__(
        self, settings: WorkerSettings, redis: Redis, find_lost_runs: Callable[[], None]
    ) -> None:
        self._redis = redis
        self._key = HEARTBEAT_KEY.format(queue=settings.worker_queue)
        self._interval = min(settings.gpu_monitor_interval_seconds, MAX_HEARTBEAT_INTERVAL_SECONDS)
        self._find_lost_runs = find_lost_runs
        self._next_search = 0.0
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, name="worker-reporter", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """The key is left to expire: another worker may share the queue."""
        self._stopped.set()
        self._thread.join(timeout=5)

    def report_once(self) -> None:
        # Separate attempts: a database outage must not hide a running worker.
        for step in (self._beat, sample_resources, self._search):
            try:
                step()
            except Exception as exc:
                logger.warning("Worker report failed (%s)", type(exc).__name__)

    def _beat(self) -> None:
        self._redis.set(self._key, "1", ex=HEARTBEAT_TTL_SECONDS)

    def _search(self) -> None:
        if time.monotonic() < self._next_search:
            return
        self._next_search = time.monotonic() + LOST_RUN_INTERVAL_SECONDS
        self._find_lost_runs()

    def _run(self) -> None:
        while True:
            self.report_once()
            if self._stopped.wait(self._interval):
                return
