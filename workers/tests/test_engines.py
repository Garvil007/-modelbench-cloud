"""Integration tests for the inference engine adapters, against a real
local mock HTTP server rather than mocked/patched requests -- consistent
with this project's "measure the real thing" testing philosophy.
"""

import asyncio
import contextlib
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.engines import (
    EngineConfig,
    EngineConnectionError,
    EngineGenerationError,
    EngineNotAvailableError,
    EngineTimeoutError,
    EngineType,
    GenerationRequest,
    TokenUsage,
    create_engine,
)
from app.engines.transformers_engine import _download_model


class _MockEngineServerHandler(BaseHTTPRequestHandler):
    slow_chat_completions = False

    def log_message(self, fmt, *args):  # noqa: A002 - silence default stderr logging
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - required method name
        if self.path == "/models":
            self._send_json(200, {"data": [{"id": "mock-model"}]})
        elif self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/get_model_info":
            self._send_json(200, {"model_path": "mock-model"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        json.loads(raw or b"{}")

        if self.path == "/chat/completions":
            if _MockEngineServerHandler.slow_chat_completions:
                time.sleep(3)
            self._send_json(
                200,
                {
                    "choices": [
                        {
                            "message": {"content": "mock vllm reply"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"completion_tokens": 3},
                },
            )
        elif self.path == "/generate":
            self._send_json(
                200,
                {
                    "text": "mock sglang reply",
                    "meta_info": {"completion_tokens": 3, "finish_reason": "stop"},
                },
            )
        else:
            self._send_json(404, {"error": "not found"})


@pytest.fixture(scope="module")
def mock_server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockEngineServerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_vllm_engine_generates_against_mock_server(mock_server_url):
    config = EngineConfig(
        engine_type=EngineType.VLLM, name="mock-vllm", endpoint_url=mock_server_url
    )
    engine = create_engine(config)
    await engine.initialize()
    try:
        await engine.load_model()
        result = await engine.generate(GenerationRequest(prompt="hello", max_tokens=8))
        assert result.text == "mock vllm reply"
        assert result.tokens_generated == 3
        assert result.finish_reason == "stop"

        health = await engine.get_health()
        assert health.healthy is True
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_sglang_engine_generates_against_mock_server(mock_server_url):
    config = EngineConfig(
        engine_type=EngineType.SGLANG, name="mock-sglang", endpoint_url=mock_server_url
    )
    engine = create_engine(config)
    await engine.initialize()
    try:
        await engine.load_model()
        result = await engine.generate(GenerationRequest(prompt="hello", max_tokens=8))
        assert result.text == "mock sglang reply"
        assert result.tokens_generated == 3

        health = await engine.get_health()
        assert health.healthy is True
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_vllm_engine_reports_unreachable_endpoint_honestly():
    """No server listening on this port -- adapter must report a real
    connection failure, never a fabricated success."""
    config = EngineConfig(
        engine_type=EngineType.VLLM,
        name="unreachable",
        endpoint_url="http://127.0.0.1:1",
        timeout_seconds=2,
    )
    engine = create_engine(config)
    await engine.initialize()
    try:
        health = await engine.get_health()
        assert health.healthy is False
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_vllm_engine_raises_timeout_on_slow_server(mock_server_url):
    """A server that takes longer than the configured timeout must
    surface as a real timeout error, never hang forever or fake a result."""
    _MockEngineServerHandler.slow_chat_completions = True
    try:
        config = EngineConfig(
            engine_type=EngineType.VLLM,
            name="slow-vllm",
            endpoint_url=mock_server_url,
            timeout_seconds=0.5,
            max_retries=0,
        )
        engine = create_engine(config)
        await engine.initialize()
        try:
            with pytest.raises((EngineTimeoutError, EngineConnectionError)):
                await engine.generate(GenerationRequest(prompt="hello", max_tokens=8))
        finally:
            await engine.shutdown()
    finally:
        _MockEngineServerHandler.slow_chat_completions = False


def test_transformers_engine_reports_missing_dependency_cleanly():
    """On a machine without torch/transformers installed, constructing and
    initializing this engine must fail with a clear, typed error -- never
    crash opaquely or silently no-op. This is what makes it safe to not
    require all three engines on every machine."""
    config = EngineConfig(
        engine_type=EngineType.TRANSFORMERS, name="tiny", model_path="sshleifer/tiny-gpt2"
    )
    engine = create_engine(config)

    try:
        import torch  # noqa: F401

        pytest.skip("torch is installed in this environment; nothing to assert here")
    except ImportError:
        pass

    with pytest.raises(EngineNotAvailableError):
        asyncio.run(engine.initialize())


PROMPT_TOKENS = 5
OUTPUT_TOKENS = 7


class _FakeTextStreamer:
    """Follows the real TextStreamer: generate() sends the prompt first, only
    `skip_prompt=True` keeps it out, and text goes to `on_finalized_text`."""

    def __init__(self, tokenizer, skip_prompt=False, **_decode_kwargs):
        self._skip_next = skip_prompt

    def put(self, text):
        if self._skip_next:
            self._skip_next = False
            return
        self.on_finalized_text(text)

    def end(self):
        self.on_finalized_text("", stream_end=True)


class _FakeInputs(dict):
    def to(self, _device):
        return self


class _FakeTokenizer:
    eos_token_id = 0

    def __call__(self, prompt, return_tensors):
        input_ids = types.SimpleNamespace(shape=(1, PROMPT_TOKENS))
        return _FakeInputs(prompt=prompt, input_ids=input_ids)


class _FakeModel:
    def __init__(self, error: Exception | None = None):
        self._error = error

    def generate(self, streamer, input_ids, prompt, stopping_criteria, **_kwargs):
        for text in (prompt, "generated ", "answer"):
            streamer.put(text)
        if self._error is not None:
            raise self._error
        streamer.end()
        return types.SimpleNamespace(shape=(1, PROMPT_TOKENS + OUTPUT_TOKENS))


class _FailingTokenizer(_FakeTokenizer):
    def __call__(self, prompt, return_tensors):
        raise RuntimeError("CUDA out of memory")


@pytest.fixture
def transformers_engine(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            TextStreamer=_FakeTextStreamer,
            StoppingCriteria=object,
            StoppingCriteriaList=list,
        ),
    )
    config = EngineConfig(engine_type=EngineType.TRANSFORMERS, name="tiny", model_path="tiny")
    engine = create_engine(config)
    engine._torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    engine._model = _FakeModel()
    engine._tokenizer = _FakeTokenizer()
    return engine


async def _collect(engine, chunks: list[str], on_usage=None) -> None:
    request = GenerationRequest(prompt="the prompt", max_tokens=8, on_usage=on_usage)
    async for chunk in engine.generate_stream(request):
        chunks.append(chunk)


def test_transformers_stream_is_complete_and_leaves_out_the_prompt(transformers_engine):
    """An echoed prompt would be timed as the first token and counted as output."""
    chunks: list[str] = []

    asyncio.run(_collect(transformers_engine, chunks))

    assert "".join(chunks) == "generated answer"


def test_transformers_stream_reports_a_crash_during_generation(transformers_engine):
    """A cut-off answer must not be counted as a successful request."""
    transformers_engine._model = _FakeModel(RuntimeError("CUDA out of memory"))
    chunks: list[str] = []

    with pytest.raises(EngineGenerationError, match="CUDA out of memory"):
        asyncio.run(asyncio.wait_for(_collect(transformers_engine, chunks), timeout=5))

    assert "".join(chunks) == "generated answer"


def test_transformers_stream_reports_a_crash_before_generation(transformers_engine):
    transformers_engine._tokenizer = _FailingTokenizer()

    with pytest.raises(EngineGenerationError, match="CUDA out of memory"):
        asyncio.run(asyncio.wait_for(_collect(transformers_engine, []), timeout=5))


def test_transformers_stream_reports_the_tokenizer_counts(transformers_engine):
    usage: list[TokenUsage] = []

    asyncio.run(_collect(transformers_engine, [], usage.append))

    assert usage == [TokenUsage(PROMPT_TOKENS, OUTPUT_TOKENS)]


def test_transformers_generation_stops_when_nobody_listens(transformers_engine):
    """After a timeout, a generation that goes on would slow down later requests."""
    stopped = threading.Event()

    class _EndlessModel:
        def generate(self, streamer, input_ids, prompt, stopping_criteria, **_kwargs):
            streamer.put(prompt)
            streamer.put("word ")
            flag = stopping_criteria[0]
            ids = types.SimpleNamespace(shape=(1, 1), device="cpu")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if flag(ids, None):
                    stopped.set()
                    return ids
                time.sleep(0.01)

    transformers_engine._torch = types.SimpleNamespace(
        no_grad=contextlib.nullcontext, full=lambda _shape, value, device: value
    )
    transformers_engine._model = _EndlessModel()

    with pytest.raises(TimeoutError):
        asyncio.run(asyncio.wait_for(_collect(transformers_engine, []), timeout=0.2))

    assert stopped.wait(timeout=2)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (
            ["config.json", "model.safetensors", "pytorch_model.bin", "onnx/model.json"],
            ["config.json", "model.safetensors"],
        ),
        (["config.json", "pytorch_model.bin", "tf_model.h5"], ["config.json", "pytorch_model.bin"]),
    ],
)
def test_model_download_fetches_one_weight_format(monkeypatch, files, expected):
    fetched = []
    hub = types.SimpleNamespace(
        list_repo_files=lambda _repo: files,
        snapshot_download=lambda _repo, allow_patterns: fetched.extend(allow_patterns),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    _download_model("owner/model")

    assert fetched == expected


def test_model_download_leaves_an_unreachable_hub_to_the_loader(monkeypatch):
    def refuse(_repo):
        raise OSError("offline")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(list_repo_files=refuse)
    )

    _download_model("owner/model")


class _ChatTokenizer(_FakeTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt, **_kwargs):
        assert add_generation_prompt
        self.messages = messages
        return _FakeInputs()


@pytest.mark.parametrize("is_chat_model", [True, False])
def test_transformers_uses_the_chat_template_only_if_there_is_one(
    transformers_engine, is_chat_model
):
    tokenizer = _ChatTokenizer()
    transformers_engine._tokenizer = tokenizer
    transformers_engine.applies_chat_template = is_chat_model

    transformers_engine._encode("Hi")

    expected = [{"role": "user", "content": "Hi"}] if is_chat_model else None
    assert getattr(tokenizer, "messages", None) == expected
