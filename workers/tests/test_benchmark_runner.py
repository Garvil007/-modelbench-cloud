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
        for word in ("mock ", "benchmark ", "reply"):
            chunk = {"choices": [{"delta": {"content": word}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def mock_server_url():
    _MockStreamingVLLMHandler.call_count = 0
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

    observations, duration_seconds = await run_benchmark(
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
    assert sorted(progress_calls) == [1, 2, 3, 4]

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
async def test_run_benchmark_respects_cancellation(mock_server_url):
    config = EngineConfig(
        engine_type=EngineType.VLLM, name="mock-vllm", endpoint_url=mock_server_url
    )

    observations, duration_seconds = await run_benchmark(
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
