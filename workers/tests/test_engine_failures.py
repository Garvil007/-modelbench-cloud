"""What the vLLM, SGLang and llama.cpp adapters make of a server that misbehaves. Every
problem has to end as one failed request or one clear error, never as a crash
of the whole run and never as a measurement."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.benchmark.runner import Workload, measure_workload, run_one
from app.engines import (
    EngineConfig,
    EngineConnectionError,
    EngineError,
    EngineGenerationError,
    EngineNotAvailableError,
    EngineType,
    GenerationRequest,
    InferenceEngine,
    create_engine,
)
from app.tasks.inference import build_engine_config

REMOTE = [EngineType.VLLM, EngineType.SGLANG, EngineType.LLAMACPP]
WORKLOAD = Workload(prompt="hi", temperature=0.0, max_output_tokens=8, timeout_seconds=5)
SECRET = "secret internals"

Reply = tuple[int, bytes]


class _Handler(BaseHTTPRequestHandler):
    reply: Callable[[str], Reply]
    delay_seconds = 0.0
    active = 0
    most_active = 0
    lock = threading.Lock()

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def _answer(self) -> None:
        with _Handler.lock:
            _Handler.active += 1
            _Handler.most_active = max(_Handler.most_active, _Handler.active)
        time.sleep(_Handler.delay_seconds)
        status, body = _Handler.reply(self.path)
        with _Handler.lock:
            _Handler.active -= 1
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

    do_GET = _answer  # noqa: N815

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        self._answer()


class _Server(ThreadingHTTPServer):
    request_queue_size = 512


@pytest.fixture
def server_url() -> Iterator[str]:
    _Handler.delay_seconds = 0.0
    _Handler.active = _Handler.most_active = 0
    server = _Server(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
async def make_engine(server_url: str):
    engines: list[InferenceEngine] = []

    async def make(engine_type: EngineType, reply: Reply | Callable, **config) -> InferenceEngine:
        _Handler.reply = staticmethod(reply if callable(reply) else lambda _path: reply)
        engine = create_engine(
            EngineConfig(
                engine_type=engine_type,
                name="mock",
                endpoint_url=server_url,
                max_retries=0,
                **config,
            )
        )
        await engine.initialize()
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        await engine.shutdown()


def _stream(*chunks: object, is_complete: bool = True) -> Reply:
    lines = [c if isinstance(c, str) else json.dumps(c) for c in chunks]
    if is_complete:
        lines.append("[DONE]")
    return 200, "".join(f"data: {line}\n\n" for line in lines).encode()


@pytest.mark.parametrize("engine_type", REMOTE)
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(_stream('{"choices": [{"del'), id="broken-json"),
        pytest.param(_stream([1, 2]), id="a-list"),
        pytest.param(_stream({"choices": "x", "text": 5}), id="wrong-types"),
        pytest.param(
            _stream(
                {"choices": [{"delta": {"content": "Hi"}}], "text": "Hi"},
                is_complete=False,
            ),
            id="cut-off",
        ),
        pytest.param((200, b"<html>secret internals</html>"), id="html"),
        pytest.param((200, b""), id="nothing"),
        pytest.param((200, b"data: [DONE]\n\n"), id="no-tokens"),
        pytest.param((401, b"secret internals"), id="unauthorized"),
        pytest.param((500, b"secret internals"), id="server-error"),
    ],
)
async def test_a_bad_stream_is_one_failed_request(make_engine, engine_type, reply) -> None:
    engine = await make_engine(engine_type, reply)

    observations, _ = await measure_workload(
        engine, WORKLOAD, num_requests=2, concurrency=1, warmup_requests=0
    )

    assert [o.success for o in observations] == [False, False]
    assert all(o.error and SECRET not in o.error for o in observations)


@pytest.mark.parametrize("engine_type", REMOTE)
@pytest.mark.parametrize(
    "body", [b"<html>secret internals</html>", b"[1]", b'{"choices": [{}]}', b'{"choices": 1}', b""]
)
async def test_a_bad_reply_is_an_engine_error(make_engine, engine_type, body) -> None:
    engine = await make_engine(engine_type, (200, body))

    with pytest.raises(EngineGenerationError) as error:
        await engine.generate(GenerationRequest(prompt="hi"))

    assert SECRET not in str(error.value)


@pytest.mark.parametrize("engine_type", REMOTE)
@pytest.mark.parametrize("body", [b"<html>secret internals</html>", b"[1]", b'{"data": 5}'])
async def test_loading_from_something_else_is_an_engine_error(
    make_engine, engine_type, body
) -> None:
    engine = await make_engine(engine_type, (200, body))

    with pytest.raises(EngineError) as error:
        await engine.load_model()

    assert SECRET not in str(error.value)


async def test_a_reply_without_text_is_empty_not_missing(make_engine) -> None:
    """vLLM sends null when a reasoning model used up its tokens thinking."""
    body = {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    engine = await make_engine(EngineType.VLLM, (200, json.dumps(body).encode()))

    assert (await engine.generate(GenerationRequest(prompt="hi"))).text == ""


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_the_first_token_can_be_a_reasoning_token(make_engine, field) -> None:
    engine = await make_engine(
        EngineType.VLLM, _stream({"choices": [{"delta": {field: "Let me think"}}]})
    )

    observation = await run_one(engine, WORKLOAD)

    assert observation.success
    assert observation.ttft_ms is not None


def _served(name: str) -> Reply:
    return 200, json.dumps({"data": [{"id": name}], "model_path": name}).encode()


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_another_model_is_never_measured_under_the_configured_name(
    make_engine, engine_type
) -> None:
    engine = await make_engine(engine_type, _served("org/other"), model_path="org/wanted")

    with pytest.raises(EngineNotAvailableError, match="org/other.*org/wanted"):
        await engine.load_model()

    health = await engine.get_health()
    assert not health.healthy


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_without_a_configured_model_the_served_one_is_used(make_engine, engine_type) -> None:
    engine = await make_engine(engine_type, _served("org/other"))

    await engine.load_model()

    assert engine.get_model_info().name == "org/other"
    assert (await engine.get_health()).healthy


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_health_tells_a_refused_key_from_an_unreachable_server(
    make_engine, engine_type
) -> None:
    engine = await make_engine(engine_type, (401, b""))

    health = await engine.get_health()

    assert not health.healthy
    assert "401" in health.detail and "API key" in health.detail


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_health_does_not_trust_any_web_server(make_engine, engine_type) -> None:
    engine = await make_engine(engine_type, (200, b"<html>hello</html>"))

    assert not (await engine.get_health()).healthy


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_a_connection_error_says_what_happened(engine_type) -> None:
    engine = create_engine(
        EngineConfig(
            engine_type=engine_type, name="x", endpoint_url="http://127.0.0.1:9", max_retries=0
        )
    )
    await engine.initialize()
    with pytest.raises(EngineConnectionError) as error:
        await engine.load_model()
    await engine.shutdown()

    assert str(error.value)


@pytest.mark.parametrize("engine_type", REMOTE)
async def test_all_concurrent_requests_reach_the_server_at_once(make_engine, engine_type) -> None:
    """httpx allows 100 connections by default. The rest would wait inside the
    client, and that wait would be reported as the engine's latency."""
    concurrency = 150
    _Handler.delay_seconds = 1.5
    chunk = {"choices": [{"delta": {"content": "Hi"}}], "text": "Hi"}
    engine = await make_engine(engine_type, _stream(chunk))

    observations, _ = await measure_workload(
        engine,
        Workload(prompt="hi", temperature=0.0, max_output_tokens=8, timeout_seconds=20),
        num_requests=concurrency,
        concurrency=concurrency,
        warmup_requests=0,
    )

    assert all(o.success for o in observations)
    assert _Handler.most_active > 120


def test_zero_retries_means_no_retries() -> None:
    row = {
        "engine_type": "vllm",
        "name": "x",
        "endpoint_url": "http://localhost:8000/v1",
        "max_retries": 0,
        "timeout_seconds": 5,
    }

    assert build_engine_config(row).max_retries == 0


@pytest.mark.parametrize(
    ("root", "method", "is_refused"),
    [
        ("Qwen/Qwen2.5-0.5B-Instruct-AWQ", "fp16", True),
        ("Qwen/Qwen2.5-0.5B-Instruct-AWQ", "awq", False),
        ("Qwen/Qwen2.5-0.5B-Instruct", "fp16", False),
    ],
)
async def test_a_label_that_the_server_contradicts_is_refused(
    make_engine, root: str, method: str, is_refused: bool
) -> None:
    """Otherwise one AWQ server would be measured twice, once called FP16."""
    body = {"data": [{"id": "alias", "root": root}]}
    engine = await make_engine(
        EngineType.VLLM, (200, json.dumps(body).encode()), quantization=method
    )

    if not is_refused:
        await engine.load_model()
        return
    with pytest.raises(EngineNotAvailableError, match="AWQ, which is not FP16"):
        await engine.load_model()
