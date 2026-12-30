import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from app.benchmark.metrics import RequestObservation
from app.benchmark.runner import WARMUP_REQUESTS
from app.db import engine
from app.tasks.benchmarks import (
    failure_message,
    request_samples,
    run_benchmark_job,
    set_job_status,
    token_count_source,
)

FAILING_REQUEST = WARMUP_REQUESTS + 2
ENGINE_TIMEOUT_SECONDS = 1


def test_keeps_each_request_together_and_only_the_error_type():
    observations = [
        RequestObservation(True, 40.0, 900.0, 64, 32, queue_wait_ms=1.5),
        RequestObservation(False, None, 50.0, 64, 0, "EngineConnectionError: bad key sk-secret"),
        RequestObservation(False, None, 3000.0, 64, 0, "RequestTimeout"),
    ]

    samples = request_samples(observations)

    assert samples[0] == {
        "request": 1,
        "success": True,
        "ttft_ms": 40.0,
        "latency_ms": 900.0,
        "queue_wait_ms": 1.5,
        "input_tokens": 64,
        "output_tokens": 32,
        "error_type": None,
    }
    assert [s["output_tokens"] for s in samples[1:]] == [None, None]
    assert [s["error_type"] for s in samples[1:]] == ["EngineConnectionError", "RequestTimeout"]
    assert "sk-secret" not in str(samples)


class _FlakyHandler(BaseHTTPRequestHandler):
    """Streams two chunks, except for one request that it leaves unanswered."""

    count = 0

    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        body = b'{"data": [{"id": "mock-model"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        _FlakyHandler.count += 1
        if _FlakyHandler.count == FAILING_REQUEST:
            time.sleep(ENGINE_TIMEOUT_SECONDS + 0.5)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for word in ("hello ", "world"):
            chunk = {"choices": [{"delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _database_ready() -> bool:
    try:
        columns = inspect(engine).get_columns("benchmark_results")
    except OperationalError:
        return False
    return any(column["name"] == "request_samples" for column in columns)


@pytest.fixture
def job_id():
    if not _database_ready():
        pytest.skip("needs a database migrated to head")
    _FlakyHandler.count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ids = {name: str(uuid.uuid4()) for name in ("model", "engine", "job")}
    url = f"http://127.0.0.1:{server.server_port}"
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO models (id, name, provider, source) "
                "VALUES (:model, :model, 't', 'manual')"
            ),
            ids,
        )
        conn.execute(
            text(
                "INSERT INTO inference_engines (id, name, engine_type, endpoint_url, dtype, "
                "device, timeout_seconds, max_retries, is_active, is_demo) VALUES "
                "(:engine, :engine, 'vllm', :url, 'auto', 'auto', :timeout, 1, false, true)"
            ),
            {**ids, "url": url, "timeout": ENGINE_TIMEOUT_SECONDS},
        )
        conn.execute(
            text(
                "INSERT INTO benchmark_jobs (id, model_id, inference_engine_id, batch_size, "
                "concurrency, input_tokens, output_tokens, num_requests, max_output_tokens, "
                "temperature, prompt_dataset, completed_requests, status) VALUES "
                "(:job, :model, :engine, 1, 1, 16, 8, 4, 8, 0, 'general', 0, 'queued')"
            ),
            ids,
        )
    yield ids["job"]
    server.shutdown()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM models WHERE id = :model"), ids)
        conn.execute(text("DELETE FROM inference_engines WHERE id = :engine"), ids)


def test_a_finished_job_stores_its_requests_and_matching_aggregates(job_id):
    run_benchmark_job(job_id)

    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM benchmark_results WHERE job_id = :id"), {"id": job_id})
            .mappings()
            .one()
        )
    samples = row["request_samples"]
    assert [s["request"] for s in samples] == [1, 2, 3, 4]
    assert [s["success"] for s in samples] == [True, False, True, True]
    assert samples[1]["error_type"] == "RequestTimeout"
    succeeded = [s for s in samples if s["success"]]
    assert sorted(s["latency_ms"] for s in succeeded) == pytest.approx(row["raw_samples"])
    assert sorted(s["ttft_ms"] for s in succeeded) == pytest.approx(row["raw_ttft_samples"])
    assert sum(s["output_tokens"] for s in succeeded) == row["total_tokens_generated"]
    assert (row["successful_requests"], row["failed_requests"]) == (3, 1)
    assert row["hardware_metadata"]["token_counts"] == "estimated"


def test_a_cancelled_job_stays_cancelled(job_id):
    set_job_status(job_id, "cancelled")
    set_job_status(job_id, "completed")

    with engine.connect() as conn:
        status = conn.execute(
            text("SELECT status FROM benchmark_jobs WHERE id = :id"), {"id": job_id}
        ).scalar_one()
    assert status == "cancelled"


def _observation(success: bool, has_measured_tokens: bool = False) -> RequestObservation:
    return RequestObservation(
        success, 1.0, 2.0, 1, 1, None if success else "E: x", 0.0, has_measured_tokens
    )


def test_a_run_without_a_successful_request_failed():
    assert failure_message([_observation(True), _observation(False)]) is None
    assert failure_message([_observation(False)] * 2) == (
        "All 2 requests failed. First error: E: x"
    )


def test_token_count_source_names_who_counted():
    assert token_count_source([_observation(True, True), _observation(False)]) == "engine"
    assert token_count_source([_observation(True)]) == "estimated"
    assert token_count_source([_observation(True, True), _observation(True)]) == "mixed"
    assert token_count_source([_observation(False)]) == "none"
