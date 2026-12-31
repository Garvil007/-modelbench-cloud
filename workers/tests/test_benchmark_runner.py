"""Integration test for the benchmark runner against a real mock vLLM
server (SSE streaming), consistent with this project's "measure the real
thing, never mock away the system under test" testing philosophy.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.benchmark import aggregate_metrics
from app.benchmark.runner import WARMUP_REQUESTS, run_benchmark
from app.engines import EngineConfig, EngineType


class _MockStreamingVLLMHandler(BaseHTTPRequestHandler):
    call_count = 0
    stall_forever = False

    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/models":
            body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length) if length else None
        _MockStreamingVLLMHandler.call_count += 1

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if _MockStreamingVLLMHandler.stall_forever:
            time.sleep(5)
            return
        for word in ("mock ", "benchmark ", "reply"):
            chunk = {"choices": [{"delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def mock_server_url():
    _MockStreamingVLLMHandler.call_count = 0
    _MockStreamingVLLMHandler.stall_forever = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockStreamingVLLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_run_benchmark_against_mock_server_end_to_end(mock_server_url):
    config = EngineConfig(
        engine_type=EngineType.VLLM, name="mock-vllm", endpoint_url=mock_server_url
    )
    progress_calls: list[int] = []

    observations, duration_seconds, _resource_usage = await run_benchmark(
        config,
        prompt_dataset="general",
        input_tokens=16,
        max_output_tokens=16,
        temperature=0.7,
        num_requests=4,
        concurrency=2,
        on_progress=progress_calls.append,
    )

    assert len(observations) == 4
    assert all(o.success for o in observations)
    assert all(o.ttft_ms is not None and o.ttft_ms > 0 for o in observations)
    assert all(o.output_tokens > 0 for o in observations)
    assert duration_seconds > 0
    assert progress_calls == sorted(progress_calls)
    assert progress_calls[-1] == 4

    # Warm-up requests happen, are not returned, and are excluded from the
    # reported count of real server calls that back the 4 measured ones.
    assert _MockStreamingVLLMHandler.call_count == WARMUP_REQUESTS + 4

    metrics = aggregate_metrics(observations, duration_seconds)
    assert metrics.total_requests == 4
    assert metrics.successful_requests == 4
    assert metrics.error_rate == 0.0
    assert metrics.requests_per_sec > 0
    assert metrics.ttft_avg_ms > 0


@pytest.mark.asyncio
async def test_run_benchmark_queue_wait_grows_when_oversubscribed(mock_server_url):
    """With concurrency=1 and 3 requests, later requests must measurably
    wait in queue behind earlier ones -- a real backpressure effect, not a
    fabricated number."""
    config = EngineConfig(
        engine_type=EngineType.VLLM, name="mock-vllm", endpoint_url=mock_server_url
    )

    observations, _duration, _resource_usage = await run_benchmark(
        config,
        prompt_dataset="general",
        input_tokens=16,
        max_output_tokens=16,
        temperature=0.7,
        num_requests=3,
        concurrency=1,
    )

    assert len(observations) == 3
    # At concurrency=1, requests run strictly in sequence, so later ones
    # necessarily queued behind earlier ones for a nonzero amount of time.
    assert max(o.queue_wait_ms for o in observations) > 0


@pytest.mark.asyncio
async def test_run_benchmark_reports_timeout_without_hanging(mock_server_url):
    """A server that never responds must surface as a real, reported
    per-request timeout, never hang the workload generator forever."""
    _MockStreamingVLLMHandler.stall_forever = True
    config = EngineConfig(
        engine_type=EngineType.VLLM,
        name="mock-vllm",
        endpoint_url=mock_server_url,
        timeout_seconds=0.3,
        max_retries=0,
    )

    observations, _duration, _resource_usage = await run_benchmark(
        config,
        prompt_dataset="general",
        input_tokens=16,
        max_output_tokens=16,
        temperature=0.7,
        num_requests=1,
        concurrency=1,
        warmup_requests=0,
    )

    assert len(observations) == 1
    assert observations[0].success is False
    assert observations[0].error == "RequestTimeout"


@pytest.mark.asyncio
async def test_run_benchmark_respects_cancellation(mock_server_url):
    config = EngineConfig(
        engine_type=EngineType.VLLM, name="mock-vllm", endpoint_url=mock_server_url
    )

    observations, duration_seconds, _resource_usage = await run_benchmark(
        config,
        prompt_dataset="general",
        input_tokens=16,
        max_output_tokens=16,
        temperature=0.7,
        num_requests=10,
        concurrency=1,
        should_cancel=lambda: True,
    )

    assert observations == []
    assert duration_seconds == 0.0


class _RejectingHandler(BaseHTTPRequestHandler):
    """Rejects the second generation request and answers the others, for both
    the vLLM and the SGLang API."""

    status = 400
    count = 0

    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        body = json.dumps({"data": [{"id": "mock-model"}], "model_path": "mock-model"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        _RejectingHandler.count += 1
        if _RejectingHandler.count == 2:
            self.send_response(_RejectingHandler.status)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {"text": "hello", "choices": [{"delta": {"content": "hello"}}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


@pytest.mark.parametrize("engine_type", [EngineType.VLLM, EngineType.SGLANG])
@pytest.mark.parametrize("status", [400, 500])
@pytest.mark.asyncio
async def test_an_http_error_fails_one_request_not_the_whole_run(engine_type, status):
    _RejectingHandler.count = 0
    _RejectingHandler.status = status
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RejectingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = EngineConfig(
        engine_type=engine_type,
        name="rejecting",
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
    )

    try:
        observations, duration, _resource_usage = await run_benchmark(
            config,
            prompt_dataset="general",
            input_tokens=16,
            max_output_tokens=16,
            temperature=0.7,
            num_requests=3,
            concurrency=1,
            warmup_requests=0,
        )
    finally:
        server.shutdown()

    assert [o.success for o in observations] == [True, False, True]
    assert observations[1].error == f"EngineGenerationError: Engine endpoint returned {status}"
    assert aggregate_metrics(observations, duration).failed_requests == 1


async def test_a_slow_database_does_not_change_the_measurement(mock_server_url):
    """Progress is saved while requests are timed. During a database outage one
    save can take many seconds, which must not count as the engine's time."""
    blocked_seconds = 2.0

    observations, duration_seconds, _ = await run_benchmark(
        EngineConfig(name="mock", engine_type=EngineType.VLLM, endpoint_url=mock_server_url),
        prompt_dataset="general",
        input_tokens=16,
        max_output_tokens=16,
        temperature=0.0,
        num_requests=4,
        concurrency=2,
        on_progress=lambda _completed: time.sleep(blocked_seconds),
    )

    assert len(observations) == 4
    assert duration_seconds < blocked_seconds / 2
    assert max(o.total_latency_ms for o in observations) < blocked_seconds * 1000 / 2
