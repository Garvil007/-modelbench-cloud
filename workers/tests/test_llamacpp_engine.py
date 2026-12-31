"""The llama.cpp adapter against a small stand-in for `llama-server`, with the
answers that the real one gives. integration/test_real_servers.py uses a real
one."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.benchmark.quantization_runner import run_quantization_benchmark
from app.engines import (
    EngineConfig,
    EngineNotAvailableError,
    EngineType,
    GenerationRequest,
    InferenceEngine,
    create_engine,
)

Q8, Q4 = "tiny-instruct-q8_0", "tiny-instruct-q4_k_m"


class _Llama(BaseHTTPRequestHandler):
    """`statuses` is None for a server with one fixed model."""

    statuses: dict[str, str] | None
    models: list[str]
    model_path = "/models/x.gguf"
    broken: set[str]
    generated_with: list[str]

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def _send(self, body: dict) -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _describe(self, name: str) -> dict:
        if _Llama.statuses is None:
            return {"id": name, "meta": {"size": 2 * 1024**3}}
        value = _Llama.statuses[name]
        if value == "failed":
            return {"id": name, "status": {"value": "unloaded", "failed": True}}
        meta = {"meta": {"size": 1024**3}} if value == "loaded" else {}
        return {"id": name, "status": {"value": value}, **meta}

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/props":
            return self._send({"model_path": _Llama.model_path})
        self._send({"data": [self._describe(name) for name in _Llama.models]})
        for name, value in (_Llama.statuses or {}).items():
            if value == "loading":
                _Llama.statuses[name] = "failed" if name in _Llama.broken else "loaded"

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/models/load":
            # As with `--models-max 1`: loading one unloads the other.
            _Llama.statuses = {name: "unloaded" for name in _Llama.models}
            _Llama.statuses[body["model"]] = "loading"
            return self._send({"success": True})
        _Llama.generated_with.append(body["model"])
        if not body.get("stream"):
            return self._send(
                {
                    "choices": [{"message": {"content": "Paris"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            )
        events = [
            {"choices": [{"delta": {"content": "Paris"}}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 1}},
        ]
        text = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        self._send(f"{text}data: [DONE]\n\n".encode())


@pytest.fixture
def server_url() -> Iterator[str]:
    _Llama.models = [Q8, Q4]
    _Llama.statuses = {Q8: "unloaded", Q4: "unloaded"}
    _Llama.broken = set()
    _Llama.generated_with = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Llama)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
async def load(server_url: str):
    engines: list[InferenceEngine] = []

    async def make(**changes: object) -> InferenceEngine:
        engine = create_engine(_config(server_url, **changes))
        engines.append(engine)
        await engine.initialize()
        await engine.load_model()
        return engine

    yield make
    for engine in engines:
        await engine.shutdown()


def _config(url: str, **changes: object) -> EngineConfig:
    options = {"name": "llama", "endpoint_url": url, "max_retries": 0, **changes}
    return EngineConfig(engine_type=EngineType.LLAMACPP, **options)  # type: ignore[arg-type]


def _serve_one(name: str, path: str) -> None:
    _Llama.models, _Llama.statuses, _Llama.model_path = [name], None, path


@pytest.mark.parametrize(("method", "file"), [("q8_0", Q8), ("q4_k_m", Q4)])
async def test_the_method_decides_which_file_runs(load, method: str, file: str) -> None:
    engine = await load(quantization=method, model_path="tiny-instruct")

    await engine.generate(GenerationRequest(prompt="hi"))

    assert engine.get_model_info().name == file
    assert _Llama.generated_with == [file]
    assert engine.get_load_metrics().load_time_seconds > 0
    assert engine.get_load_metrics().model_size_disk_gb == 1.0


async def test_a_comparison_measures_each_file_and_skips_a_missing_one(server_url: str) -> None:
    results = {
        method: await run_quantization_benchmark(
            _config(server_url, quantization=method),
            prompt_dataset="general",
            input_tokens=8,
            max_output_tokens=4,
            temperature=0.0,
            num_requests=2,
            run_quality_eval=False,
            warmup_requests=0,
        )
        for method in ("q8_0", "q4_k_m", "q2_k")
    }

    assert [r.supported for r in results.values()] == [True, True, False]
    assert _Llama.generated_with == [Q8, Q8, Q4, Q4]
    assert "Q2_K" in results["q2_k"].skip_reason


async def test_a_model_that_is_loaded_already_has_no_load_time(load) -> None:
    _Llama.statuses = {Q8: "loaded", Q4: "unloaded"}

    engine = await load(quantization="q8_0")

    assert engine.get_load_metrics().load_time_seconds is None
    assert engine.get_load_metrics().model_size_disk_gb == 1.0


async def test_a_file_that_does_not_load_is_reported(load) -> None:
    _Llama.broken = {Q4}

    with pytest.raises(EngineNotAvailableError, match="could not load"):
        await load(quantization="q4_k_m")


async def test_several_models_and_no_choice_is_an_error(load) -> None:
    with pytest.raises(EngineNotAvailableError, match="Several models"):
        await load()


async def test_a_server_with_one_model_needs_no_choice(load) -> None:
    _serve_one("alias", "/models/tiny-q8_0.gguf")

    engine = await load()

    assert engine.get_model_info().name == "alias"
    assert engine.get_load_metrics().model_size_disk_gb == 2.0


async def test_an_alias_does_not_hide_the_file(load) -> None:
    _serve_one("alias", "/models/tiny-q8_0.gguf")

    assert (await load(quantization="q8_0")).get_model_info().name == "alias"
    with pytest.raises(EngineNotAvailableError, match="Q4_K_M"):
        await load(quantization="q4_k_m")


async def test_an_address_with_v1_works_too(server_url: str) -> None:
    engine = create_engine(_config(f"{server_url}/v1", quantization="q8_0"))
    await engine.initialize()

    assert (await engine.get_health()).healthy
    await engine.shutdown()
