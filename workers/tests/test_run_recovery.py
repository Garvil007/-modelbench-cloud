"""What a run does when its message arrives twice, when its worker dies, and
when somebody cancels it in between. Uses a real HTTP server and a migrated
database."""

import json
import threading
import uuid
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from app import db
from app.db import engine
from app.tasks import benchmarks, load_tests, quantization
from app.tasks.benchmarks import run_benchmark_job
from app.tasks.load_tests import run_load_test
from app.tasks.quantization import run_quantization_comparison


class _Engine(BaseHTTPRequestHandler):
    """Streams one short answer. `on_request` lets a test act mid-run."""

    protocol_version = "HTTP/1.1"
    posts = 0
    on_request: Callable[[int], None] | None = None

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def _reply(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._reply(json.dumps({"data": [{"id": "served"}]}).encode())

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        _Engine.posts += 1
        if _Engine.on_request:
            _Engine.on_request(_Engine.posts)
        chunks = [
            {"choices": [{"delta": {"content": "Hi"}}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        ]
        lines = [*(json.dumps(c) for c in chunks), "[DONE]"]
        self._reply("".join(f"data: {line}\n\n" for line in lines).encode())


@pytest.fixture
def server() -> Iterator[str]:
    _Engine.posts = 0
    _Engine.on_request = None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.fixture
def queue_run(add: Callable[..., str], server: str) -> Callable[..., str]:
    def insert(table: str, status: str = "queued", **extra: object) -> str:
        run_id = add(table, status=status, **extra)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE inference_engines SET endpoint_url = :url WHERE id = "
                    f"(SELECT inference_engine_id FROM {table} WHERE id = :id)"
                ),
                {"url": server, "id": run_id},
            )
        return run_id

    return insert


def _row(table: str, row_id: str) -> dict:
    with engine.connect() as conn:
        query = text(f"SELECT * FROM {table} WHERE id = :id")
        return dict(conn.execute(query, {"id": row_id}).mappings().one())


def _steps(column: str, parent_id: str) -> list[tuple]:
    with engine.connect() as conn:
        return [
            tuple(row)
            for row in conn.execute(
                text(
                    "SELECT j.concurrency, j.quantization, j.status::text, r.id IS NOT NULL "
                    "FROM benchmark_jobs j LEFT JOIN benchmark_results r ON r.job_id = j.id "
                    f"WHERE j.{column} = :id ORDER BY j.created_at"
                ),
                {"id": parent_id},
            )
        ]


def test_a_benchmark_delivered_twice_runs_once(queue_run: Callable[..., str]) -> None:
    job_id = queue_run("benchmark_jobs")
    run_benchmark_job(job_id)
    first, requests = _row("benchmark_jobs", job_id), _Engine.posts

    run_benchmark_job(job_id)

    assert first["status"] == "completed", first["error_message"]
    assert _row("benchmark_jobs", job_id) == first
    assert _Engine.posts == requests


def test_a_load_test_delivered_twice_runs_once(queue_run: Callable[..., str]) -> None:
    run_id = queue_run("load_tests", concurrency_levels="[1, 2]")
    run_load_test(run_id)
    run_load_test(run_id)

    assert _row("load_tests", run_id)["status"] == "completed"
    assert _steps("load_test_id", run_id) == [
        (1, None, "completed", True),
        (2, None, "completed", True),
    ]


def test_a_comparison_delivered_twice_runs_once(queue_run: Callable[..., str]) -> None:
    run_id = queue_run("quantization_comparisons")
    run_quantization_comparison(run_id)
    run_quantization_comparison(run_id)

    assert _row("quantization_comparisons", run_id)["status"] == "completed"
    assert [step[1] for step in _steps("quantization_comparison_id", run_id)] == ["fp16", "awq"]


def test_a_run_that_was_given_up_is_not_overwritten(queue_run: Callable[..., str]) -> None:
    """The worker was slow or cut off, the run was marked failed, and then the
    worker finished after all."""
    job_id = queue_run("benchmark_jobs")

    def give_up(_: int) -> None:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE benchmark_jobs SET status = 'failed', error_message = 'lost' "
                    "WHERE id = :id"
                ),
                {"id": job_id},
            )

    _Engine.on_request = give_up
    run_benchmark_job(job_id)

    row = _row("benchmark_jobs", job_id)
    assert (row["status"], row["error_message"]) == ("failed", "lost")


def _requeue(table: str, run_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE {table} SET status = 'queued' WHERE id = :id"), {"id": run_id})


class WorkerDied(BaseException):
    """Not an Exception, so the task cannot handle it, like a killed process."""


def test_a_load_test_continues_after_the_last_finished_level(
    queue_run: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = queue_run("load_tests", concurrency_levels="[1, 2, 4]")
    save = load_tests.save_benchmark_result
    saved: list[str] = []

    def die_on_the_second(job_id: str, *args: object) -> None:
        if len(saved) == 1:
            raise WorkerDied
        save(job_id, *args)
        saved.append(job_id)

    monkeypatch.setattr(load_tests, "save_benchmark_result", die_on_the_second)
    with pytest.raises(WorkerDied):
        run_load_test(run_id)
    assert [step[2] for step in _steps("load_test_id", run_id)] == ["completed", "running"]

    monkeypatch.setattr(load_tests, "save_benchmark_result", save)
    _requeue("load_tests", run_id)
    run_load_test(run_id)

    row = _row("load_tests", run_id)
    assert (row["status"], row["attempt"]) == ("completed", 2)
    assert _steps("load_test_id", run_id) == [
        (level, None, "completed", True) for level in (1, 2, 4)
    ]
    # The finished level is the one that the first worker measured.
    assert str(_row("benchmark_jobs", saved[0])["load_test_id"]) == run_id


def test_a_comparison_continues_after_the_last_finished_method(
    queue_run: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker dies after the timings were saved but before the rest was, so
    the method is not finished although its step says so."""
    run_id = queue_run("quantization_comparisons")
    save = quantization._save_quantization_result

    def die(*_: object) -> None:
        raise WorkerDied

    monkeypatch.setattr(quantization, "_save_quantization_result", die)
    with pytest.raises(WorkerDied):
        run_quantization_comparison(run_id)

    monkeypatch.setattr(quantization, "_save_quantization_result", save)
    _requeue("quantization_comparisons", run_id)
    run_quantization_comparison(run_id)

    assert _row("quantization_comparisons", run_id)["status"] == "completed"
    assert [step[1:] for step in _steps("quantization_comparison_id", run_id)] == [
        ("fp16", "completed", True),
        ("awq", "completed", True),
    ]


def test_a_worker_that_was_replaced_cannot_change_the_run(
    queue_run: Callable[..., str],
) -> None:
    """The first worker lost its connection for a while. Meanwhile a second one
    took the load test over and finished it."""
    run_id = queue_run("load_tests", concurrency_levels="[1, 2]")
    has_finished = threading.Event()

    def take_over(_: int) -> None:
        _Engine.on_request = None
        _requeue("load_tests", run_id)
        run_load_test(run_id)
        has_finished.set()

    _Engine.on_request = take_over
    run_load_test(run_id)
    assert has_finished.wait(timeout=30)

    row = _row("load_tests", run_id)
    assert (row["status"], row["attempt"], row["error_message"]) == ("completed", 2, None)
    assert _steps("load_test_id", run_id) == [
        (1, None, "completed", True),
        (2, None, "completed", True),
    ]


def test_a_cancelled_run_does_not_start_when_its_message_arrives(
    queue_run: Callable[..., str],
) -> None:
    run_id = queue_run("load_tests", status="cancelled")

    run_load_test(run_id)

    assert _row("load_tests", run_id)["status"] == "cancelled"
    assert _Engine.posts == 0


def test_a_cancelled_level_keeps_the_finished_ones(queue_run: Callable[..., str]) -> None:
    run_id = queue_run("load_tests", concurrency_levels="[1, 2]", num_requests=4)

    def cancel(posts: int) -> None:
        # Level 1 takes 3 warm-up and 4 measured requests.
        if posts == 8:
            with engine.begin() as conn:
                conn.execute(
                    text("UPDATE load_tests SET status = 'cancelled' WHERE id = :id"),
                    {"id": run_id},
                )

    _Engine.on_request = cancel
    run_load_test(run_id)

    assert _row("load_tests", run_id)["status"] == "cancelled"
    assert _steps("load_test_id", run_id) == [
        (1, None, "completed", True),
        (2, None, "cancelled", False),
    ]


def test_a_short_database_outage_does_not_lose_a_finished_benchmark(
    queue_run: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = queue_run("benchmark_jobs")
    monkeypatch.setattr(db, "RETRY_DELAYS_SECONDS", (0, 0))
    failures = [OperationalError("insert", {}, Exception("server closed the connection"))]

    class Flaky:
        def begin(self):
            if failures and _Engine.posts >= 4:
                raise failures.pop()
            return engine.begin()

        def connect(self):
            return engine.connect()

    monkeypatch.setattr(benchmarks, "engine", Flaky())
    run_benchmark_job(job_id)

    assert failures == []
    assert _row("benchmark_jobs", job_id)["status"] == "completed"


def test_a_result_names_the_model_that_really_ran(queue_run: Callable[..., str]) -> None:
    job_id = queue_run("benchmark_jobs")
    run_benchmark_job(job_id)

    with engine.connect() as conn:
        query = text("SELECT hardware_metadata FROM benchmark_results WHERE job_id = :id")
        metadata = conn.execute(query, {"id": job_id}).scalar_one()
    assert metadata["served_model"] == "served"


def test_an_unknown_run_is_ignored(add: Callable[..., str]) -> None:
    for task in (run_benchmark_job, run_load_test, run_quantization_comparison):
        task(str(uuid.uuid4()))
