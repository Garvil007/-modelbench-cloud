"""How the remote adapters read a server's stream: which chunk is the first
token, whose token counts are used, and what a server failure turns into."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.benchmark.runner import Workload, run_one
from app.engines import (
    EngineConfig,
    EngineGenerationError,
    EngineType,
    GenerationRequest,
    TokenUsage,
    create_engine,
)

VLLM_CHUNKS = [
    {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
    {"choices": [{"delta": {"content": "Hello"}}]},
    {"choices": [{"delta": {"content": None}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4}},
]
SGLANG_CHUNKS = [
    {"text": "Hel", "meta_info": {"prompt_tokens": 11, "completion_tokens": 1}},
    {"text": "Hello", "meta_info": {"prompt_tokens": 11, "completion_tokens": 4}},
]


class _Handler(BaseHTTPRequestHandler):
    chunks: list[dict] = []
    body: dict = {}
    received: list[dict] = []

    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def do_POST(self) -> None:  # noqa: N802
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.received.append(payload)
        self.send_response(200)
        self.end_headers()
        if not payload.get("stream"):
            self.wfile.write(json.dumps(_Handler.body).encode())
            return
        for chunk in _Handler.chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server_url():
    _Handler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
async def make_engine(server_url):
    engines = []

    async def make(engine_type: EngineType):
        engine = create_engine(
            EngineConfig(engine_type=engine_type, name="mock", endpoint_url=server_url)
        )
        await engine.initialize()
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        await engine.shutdown()


WORKLOAD = Workload(prompt="hi", temperature=0.0, max_output_tokens=8, timeout_seconds=5)


@pytest.mark.parametrize(
    ("engine_type", "chunks", "expected"),
    [
        (EngineType.VLLM, VLLM_CHUNKS, ["Hello"]),
        (EngineType.SGLANG, SGLANG_CHUNKS, ["Hel", "lo"]),
    ],
)
async def test_yields_only_generated_text_and_reports_the_server_counts(
    make_engine, engine_type, chunks, expected
):
    _Handler.chunks = chunks
    usage: list[TokenUsage] = []
    engine = await make_engine(engine_type)

    request = GenerationRequest(prompt="hi", on_usage=usage.append)
    received = [text async for text in engine.generate_stream(request)]

    assert received == expected
    assert usage == [TokenUsage(input_tokens=11, output_tokens=4)]


async def test_vllm_is_asked_for_its_token_counts(make_engine):
    _Handler.chunks = VLLM_CHUNKS
    engine = await make_engine(EngineType.VLLM)

    await run_one(engine, WORKLOAD)

    assert _Handler.received[0]["stream_options"] == {"include_usage": True}


async def test_a_run_uses_the_server_counts_and_says_so(make_engine):
    _Handler.chunks = VLLM_CHUNKS
    observation = await run_one(await make_engine(EngineType.VLLM), WORKLOAD)

    assert (observation.input_tokens, observation.output_tokens) == (11, 4)
    assert observation.has_measured_tokens


async def test_counts_are_estimated_when_the_server_reports_none(make_engine):
    _Handler.chunks = VLLM_CHUNKS[:-1]
    observation = await run_one(await make_engine(EngineType.VLLM), WORKLOAD)

    assert observation.output_tokens == 1
    assert not observation.has_measured_tokens


@pytest.mark.parametrize("engine_type", [EngineType.VLLM, EngineType.SGLANG])
async def test_an_error_inside_the_stream_fails_the_request(make_engine, engine_type):
    _Handler.chunks = [{"error": {"message": "secret internals"}}]
    observation = await run_one(await make_engine(engine_type), WORKLOAD)

    assert observation.success is False
    assert "secret" not in (observation.error or "")


@pytest.mark.parametrize("engine_type", [EngineType.VLLM, EngineType.SGLANG])
async def test_an_unexpected_reply_is_not_quoted(make_engine, engine_type):
    _Handler.body = {"detail": "secret internals"}
    engine = await make_engine(engine_type)

    with pytest.raises(EngineGenerationError) as error:
        await engine.generate(GenerationRequest(prompt="hi"))

    assert "secret" not in str(error.value)


async def test_sglang_finish_reason_is_always_text(make_engine):
    _Handler.body = {"text": "x", "meta_info": {"finish_reason": {"type": "length", "length": 8}}}
    engine = await make_engine(EngineType.SGLANG)

    result = await engine.generate(GenerationRequest(prompt="hi"))

    assert result.finish_reason == "length"
