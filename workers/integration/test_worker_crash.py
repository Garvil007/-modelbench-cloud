"""Kills a real worker in the middle of a run and starts another one. Uses the
real queue, database, lease and Celery; only the model is a small HTTP server.

    DATABASE_URL=... REDIS_URL=... python -m pytest integration/test_worker_crash.py

The Redis database is emptied, so do not point it at one that is in use."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from celery import Celery
from redis import Redis
from sqlalchemy import text

from app.core.config import get_worker_settings
from app.db import engine
from tests.conftest import add  # noqa: F401 - a fixture

REDIS_URL = get_worker_settings().redis_url
WAIT_SECONDS = 60


class _Engine(BaseHTTPRequestHandler):
    prompts = 0
    delay_seconds = 0.05

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def _reply(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._reply(json.dumps({"data": [{"id": "small"}]}).encode())

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        _Engine.prompts += 1
        time.sleep(_Engine.delay_seconds)
        chunk = json.dumps({"choices": [{"delta": {"content": "hi"}}]})
        self._reply(f"data: {chunk}\n\ndata: [DONE]\n\n".encode())


@pytest.fixture
def engine_url() -> Iterator[str]:
    _Engine.prompts = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def start_worker(tmp_path: Path) -> Iterator[Callable[[], subprocess.Popen]]:
    Redis.from_url(REDIS_URL).flushdb()
    workers: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        log = (tmp_path / f"worker-{len(workers)}.log").open("w")
        worker = subprocess.Popen(
            [sys.executable, "-m", "integration.worker_with_short_lease"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        workers.append(worker)
        return worker

    yield start
    for worker in workers:
        _kill(worker)
    for path in sorted(tmp_path.glob("worker-*.log")):
        # Shown by pytest if the test failed.
        print(path.name, path.read_text(errors="replace")[-3000:], sep="\n")


def _kill(worker: subprocess.Popen) -> None:
    """Like a power cut: nothing in the worker gets a chance to clean up."""
    if worker.poll() is None:
        if sys.platform == "win32":
            worker.kill()
        else:
            os.killpg(worker.pid, signal.SIGKILL)
    worker.wait(timeout=10)


def _send(task: str, run_id: str) -> None:
    Celery(broker=REDIS_URL).send_task(task, args=[run_id], task_id=run_id, queue="celery")


def _wait_for(condition: Callable[[], object], what: str) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail(f"waited {WAIT_SECONDS} s for {what}")
        time.sleep(0.1)


def _read(query: str, run_id: str) -> list:
    with engine.connect() as conn:
        return list(conn.execute(text(query), {"id": uuid.UUID(run_id)}).all())


def _use_engine(table: str, run_id: str, url: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE inference_engines SET endpoint_url = :url, model_path = NULL "
                f"WHERE id = (SELECT inference_engine_id FROM {table} WHERE id = :id)"
            ),
            {"url": url, "id": run_id},
        )


def test_a_load_test_survives_the_death_of_its_worker(
    add,  # noqa: F811
    engine_url: str,
    start_worker: Callable[[], subprocess.Popen],
) -> None:
    run_id = add("load_tests", status="queued", concurrency_levels="[1, 2, 4]", num_requests=40)
    _use_engine("load_tests", run_id, engine_url)
    levels = (
        "SELECT concurrency, status, id FROM benchmark_jobs WHERE load_test_id = :id "
        "ORDER BY concurrency, created_at"
    )

    def statuses() -> list[str]:
        return [row.status for row in _read(levels, run_id)]

    first = start_worker()
    _send("load_tests.run", run_id)
    _wait_for(lambda: statuses() == ["completed", "running"], "the second level")
    finished_level = _read(levels, run_id)[0].id
    _kill(first)
    start_worker()

    def is_over() -> bool:
        [row] = _read("SELECT status FROM load_tests WHERE id = :id", run_id)
        return row.status in ("completed", "failed")

    _wait_for(is_over, "the end of the run")
    [run] = _read("SELECT status, attempt, error_message FROM load_tests WHERE id = :id", run_id)
    rows = _read(levels, run_id)
    assert (run.status, run.attempt, run.error_message) == ("completed", 2, None)
    assert [(r.concurrency, r.status) for r in rows] == [
        (1, "completed"),
        (2, "completed"),
        (4, "completed"),
    ]
    assert rows[0].id == finished_level
    results = "SELECT 1 FROM benchmark_results r JOIN benchmark_jobs j ON j.id = r.job_id "
    assert len(_read(f"{results} WHERE j.load_test_id = :id", run_id)) == 3


def test_a_benchmark_that_lost_its_worker_fails_with_the_reason(
    add,  # noqa: F811
    engine_url: str,
    start_worker: Callable[[], subprocess.Popen],
) -> None:
    run_id = add("benchmark_jobs", status="queued", num_requests=500)
    _use_engine("benchmark_jobs", run_id, engine_url)

    first = start_worker()
    _send("benchmarks.run", run_id)
    _wait_for(lambda: _Engine.prompts > 10, "the first requests")
    _kill(first)
    start_worker()

    query = "SELECT status, error_message FROM benchmark_jobs WHERE id = :id"
    _wait_for(lambda: _read(query, run_id)[0].status == "failed", "the run to be given up")
    assert "worker" in _read(query, run_id)[0].error_message
    assert _read("SELECT 1 FROM benchmark_results WHERE job_id = :id", run_id) == []


def test_a_queued_run_survives_the_loss_of_the_queue(
    add,  # noqa: F811
    engine_url: str,
    start_worker: Callable[[], subprocess.Popen],
) -> None:
    """Redis without persistence starts empty. The row in the database remains."""
    run_id = add("benchmark_jobs", status="queued", num_requests=2)
    _use_engine("benchmark_jobs", run_id, engine_url)
    _send("benchmarks.run", run_id)
    Redis.from_url(REDIS_URL).flushdb()

    start_worker()

    query = "SELECT status FROM benchmark_jobs WHERE id = :id"
    _wait_for(lambda: _read(query, run_id)[0].status == "completed", "the run")
