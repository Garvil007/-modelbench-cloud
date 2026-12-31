import ssl
from functools import lru_cache

from celery import Celery, Task
from celery.signals import (
    task_postrun,
    task_prerun,
    worker_process_init,
    worker_ready,
    worker_shutdown,
)
from redis import Redis

from app.core.config import get_worker_settings

settings = get_worker_settings()

celery_app = Celery(
    "modelbench_worker",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "app.tasks.health",
        "app.tasks.benchmarks",
        "app.tasks.inference",
        "app.tasks.load_tests",
        "app.tasks.quantization",
        "app.tasks.evaluations",
    ],
)

# Without a limit, a connection that broke silently would stop the lease and
# heartbeat threads for good.
REDIS_TIMEOUT_SECONDS = 10

# Redis hands a job to a second worker if the first has not finished with it after
# this long, so it has to outlast the longest benchmark.
VISIBILITY_TIMEOUT_SECONDS = 24 * 60 * 60

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_default_queue=settings.worker_queue,
    # Take one job at a time, so waiting jobs stay available to other workers.
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": VISIBILITY_TIMEOUT_SECONDS},
    broker_connection_retry_on_startup=True,
)

if settings.redis_url.startswith("rediss://"):
    # Celery refuses a rediss:// URL without an explicit certificate policy.
    tls = {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    celery_app.conf.update(broker_use_ssl=tls, redis_backend_use_ssl=tls)


@lru_cache
def _redis() -> Redis:
    """One connection pool per process, not one per job."""
    return Redis.from_url(
        settings.redis_url,
        socket_timeout=REDIS_TIMEOUT_SECONDS,
        socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
    )


def _send_run(task: str, run_id: str, queue: str) -> None:
    celery_app.send_task(task, args=[run_id], task_id=run_id, queue=queue, ignore_result=True)


@worker_process_init.connect
def _drop_inherited_connections(**_: object) -> None:
    """A forked process must not share the parent's database sockets."""
    from app.db import engine

    engine.dispose(close=False)


@task_prerun.connect
def _hold_lease(sender: object, task: Task, args: tuple, **_: object) -> None:
    from app.services.lost_runs import RUN_TASKS, RunLease

    if task.name in RUN_TASKS and args:
        task.request.run_lease = RunLease(_redis(), str(args[0]))
        task.request.run_lease.start()


@task_postrun.connect
def _release_lease(sender: object, task: Task, **_: object) -> None:
    lease = getattr(task.request, "run_lease", None)
    if lease is not None:
        lease.stop()


@worker_ready.connect
def _start_reporter(sender: object, **_: object) -> None:
    from app.db import engine
    from app.services.lost_runs import LostRunFinder
    from app.services.reporter import WorkerReporter

    finder = LostRunFinder(_redis(), engine, _send_run)
    reporter = WorkerReporter(settings, _redis(), finder.check)
    worker_shutdown.connect(lambda **_: reporter.stop(), weak=False)
    reporter.start()
