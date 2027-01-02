"""Speculative decoding is fixed when a server starts, so these tests are about
finding out what runs there and refusing everything else. The servers are local
HTTP servers that answer in the formats of the real ones."""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlalchemy import text

from app.benchmark.runner import run_benchmark
from app.db import engine as database
from app.engines import EngineConfig, EngineNotAvailableError, EngineType, create_engine
from app.engines.speculative import (
    SpeculativeConfig,
    SpeculativeState,
    parse_speculative_config,
    verify,
)
from app.engines.types import EngineTimeoutError
from app.engines.vllm_engine import VLLMEngine
from app.engines.vllm_speculative import read_metrics, read_server_info
from app.tasks import benchmarks, inference

TARGET, DRAFT = "org/target", "org/draft"
WANTED = SpeculativeConfig("eagle3", TARGET, DRAFT, 3)

# As printed by vLLM 0.10.2 and 0.36.0.
VLLM_TEXT = (
    f"model='{TARGET}', speculative_config=SpeculativeConfig(method='eagle3', "
    f"model='{DRAFT}', num_spec_tokens=3), tokenizer='{TARGET}', revision=None"
)
VLLM_OBJECT = {
    "model_config": {"model": TARGET, "revision": None},
    "speculative_config": {
        "method": "eagle3",
        "custom_method": None,
        "model": DRAFT,
        "revision": None,
        "num_speculative_tokens": 3,
        "rejection_sample_method": "standard",
    },
}
COUNTERS = "".join(
    f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{n}"}} 0.0\n'
    for n in range(3)
)
VLLM_METRICS = (
    'vllm:num_requests_running{engine="0"} 0.0\n'
    'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 0.0\n' + COUNTERS
)
SGLANG_INFO = {
    "model_path": TARGET,
    "revision": None,
    "speculative_algorithm": "EAGLE3",
    "speculative_draft_model_path": DRAFT,
    "speculative_draft_model_revision": None,
    "speculative_num_steps": 3,
    "speculative_eagle_topk": 1,
    "speculative_num_draft_tokens": 4,
    "version": "0.5.5",
}


class Server:
    """Answers GET requests from `pages` and streams one short answer."""

    def __init__(self) -> None:
        self.pages: dict[str, object] = {}
        self.posts = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def _send(self, status: int, kind: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                page = outer.pages.get(self.path.split("?")[0])
                body = page if isinstance(page, str) else json.dumps(page)
                self._send(404 if page is None else 200, "text/plain", body.encode())

            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.posts += 1
                event = {
                    "choices": [{"delta": {"content": "hi"}}],
                    "text": "hi",
                    "meta_info": {"prompt_tokens": 1, "completion_tokens": 1},
                }
                body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
                self._send(200, "text/event-stream", body)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@pytest.fixture
def server():
    running = Server()
    yield running
    running.http.shutdown()
    running.http.server_close()


@pytest.fixture
def vllm(server: Server) -> Server:
    server.pages = {
        "/v1/models": {"data": [{"id": TARGET, "root": TARGET}]},
        "/version": {"version": "0.36.0"},
        "/metrics": VLLM_METRICS,
    }
    return server


def _config(server: Server, engine_type: EngineType = EngineType.VLLM, **extra) -> EngineConfig:
    suffix = "/v1" if engine_type != EngineType.SGLANG else ""
    return EngineConfig(
        engine_type=engine_type,
        name="server",
        model_path=TARGET,
        endpoint_url=server.url + suffix,
        max_retries=0,
        **extra,
    )


async def _detect(config: EngineConfig) -> SpeculativeState:
    adapter = create_engine(config)
    await adapter.initialize()
    try:
        await adapter.load_model()
        return await adapter.detect_speculative()
    finally:
        await adapter.shutdown()


async def _run(config: EngineConfig) -> dict:
    models = []
    observations, _, _ = await run_benchmark(
        config,
        prompt_dataset="general",
        input_tokens=4,
        max_output_tokens=4,
        temperature=0.0,
        num_requests=2,
        concurrency=1,
        warmup_requests=0,
        on_ready=models.append,
    )
    assert all(o.success for o in observations)
    return models[0].extra


@pytest.mark.parametrize("info", [VLLM_TEXT, VLLM_OBJECT], ids=["0.10.2", "0.36.0"])
async def test_vllm_in_development_mode_confirms_every_setting(vllm: Server, info) -> None:
    vllm.pages["/server_info"] = {"vllm_config": info}
    state = await _detect(_config(vllm))
    assert state.source == "/server_info"
    assert state.engine_version == "0.36.0"
    verified = verify(WANTED, state, "vLLM")
    assert verified["unconfirmed"] == []
    assert verified["verified"] == [
        "method",
        "target_model",
        "draft_model",
        "num_speculative_tokens",
    ]


async def test_vllm_metrics_confirm_only_that_it_is_on_and_the_tokens(vllm: Server) -> None:
    verified = verify(WANTED, await _detect(_config(vllm)), "vLLM")
    assert verified["source"] == "/metrics"
    assert verified["verified"] == ["target_model", "num_speculative_tokens"]
    assert verified["unconfirmed"] == ["method", "draft_model"]
    assert "VLLM_SERVER_DEV_MODE" in verified["detail"]


async def test_a_model_served_under_another_name_is_still_the_target(vllm: Server) -> None:
    vllm.pages["/v1/models"] = {"data": [{"id": TARGET, "root": "/models/weights"}]}
    vllm.pages["/server_info"] = {
        "vllm_config": VLLM_OBJECT | {"model_config": {"model": "/models/weights"}}
    }
    assert "target_model" in verify(WANTED, await _detect(_config(vllm)), "vLLM")["verified"]


@pytest.mark.parametrize("path", ["/server_info", "/get_server_info"])
async def test_sglang_confirms_every_setting(server: Server, path: str) -> None:
    server.pages = {"/model_info": {"model_path": TARGET}, path: SGLANG_INFO}
    state = await _detect(_config(server, EngineType.SGLANG))
    assert state.source == path
    wanted = SpeculativeConfig("eagle3", TARGET, DRAFT, 3, engine_options={"eagle_topk": 1})
    verified = verify(wanted, state, "SGLang")
    assert verified["unconfirmed"] == []
    assert verified["engine_options"] == {"num_steps": 3, "eagle_topk": 1}
    assert verified["undeclared"] == []
    assert verified["engine_version"] == "0.5.5"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"speculative_algorithm": None}, "runs without speculative decoding"),
        ({"speculative_algorithm": "STANDALONE"}, "method is draft_model, not eagle3"),
        ({"speculative_draft_model_path": "org/other"}, "draft_model is org/other"),
        ({"speculative_num_draft_tokens": 8}, "num_speculative_tokens is 7, not 3"),
        ({"model_path": "org/else"}, "target_model is org/else"),
    ],
)
async def test_a_server_that_runs_something_else_is_refused(
    server: Server, change: dict, message: str
) -> None:
    server.pages = {"/model_info": {"model_path": TARGET}, "/server_info": SGLANG_INFO | change}
    with pytest.raises(EngineNotAvailableError, match=message):
        await _run(_config(server, EngineType.SGLANG, speculative=WANTED))
    assert server.posts == 0, "nothing may be measured"


async def test_a_slow_server_info_still_leaves_the_metrics(
    vllm: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def time_out(*args: object, **options: object) -> dict:
        raise EngineTimeoutError("too slow")

    monkeypatch.setattr(VLLMEngine, "_request_object", time_out)
    found = await VLLMEngine(_config(vllm))._read_server_info(vllm.url)
    assert found is None


async def test_simulated_acceptance_is_refused(vllm: Server) -> None:
    speculative = VLLM_OBJECT["speculative_config"] | {"rejection_sample_method": "synthetic"}
    vllm.pages["/server_info"] = {"vllm_config": {"speculative_config": speculative}}
    with pytest.raises(EngineNotAvailableError, match="simulates"):
        await _run(_config(vllm, speculative=WANTED))
    assert vllm.posts == 0


async def test_a_standard_vllm_server_is_refused_for_a_speculative_run(vllm: Server) -> None:
    vllm.pages["/metrics"] = 'vllm:num_requests_running{engine="0"} 0.0\n'
    with pytest.raises(EngineNotAvailableError, match="runs without speculative decoding"):
        await _run(_config(vllm, speculative=WANTED))


@pytest.mark.parametrize("metrics", [None, "", "python_info 1.0\n"])
async def test_a_server_that_does_not_say_is_refused(vllm: Server, metrics) -> None:
    vllm.pages["/metrics"] = metrics
    with pytest.raises(EngineNotAvailableError, match="cannot be verified"):
        await _run(_config(vllm, speculative=WANTED))


async def test_llamacpp_is_not_mistaken_for_vllm(vllm: Server) -> None:
    vllm.pages["/models"] = vllm.pages["/v1/models"]
    vllm.pages["/server_info"] = {"vllm_config": VLLM_OBJECT}
    with pytest.raises(EngineNotAvailableError, match="does not support it"):
        await _run(_config(vllm, EngineType.LLAMACPP, speculative=WANTED))


async def test_a_verified_run_records_what_was_confirmed(vllm: Server) -> None:
    extra = await _run(_config(vllm, speculative=WANTED))
    assert extra["speculative_decoding"]["source"] == "/metrics"
    assert vllm.posts == 2


async def test_a_standard_run_never_asks_about_speculative_decoding(vllm: Server) -> None:
    """Otherwise a server without these pages could no longer be measured."""
    vllm.pages = {"/v1/models": vllm.pages["/v1/models"]}
    assert "speculative_decoding" not in await _run(_config(vllm))


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"vllm_config": 5},
        {"vllm_config": "changed"},
        {"vllm_config": {}},
        {"vllm_config": {"speculative_config": "eagle3"}},
    ],
)
def test_an_unknown_server_info_falls_back_to_the_metrics(body: dict) -> None:
    assert read_server_info(body) is None


@pytest.mark.parametrize("config", ["model='x', speculative_config=None, a=1", {}])
def test_server_info_without_speculative_decoding(config) -> None:
    config = config or {"speculative_config": None}
    state = read_server_info({"vllm_config": config})
    assert state is not None and state.is_active is False


def test_a_model_name_with_braces_does_not_hide_the_tokens() -> None:
    named = VLLM_METRICS.replace('engine="0"', 'engine="0",model_name="a/b{x}"')
    assert read_metrics(named).num_speculative_tokens == 3


async def test_settings_the_user_left_out_are_recorded(server: Server) -> None:
    """Otherwise a tree and a line of tokens would look like the same setup."""
    changed = {"speculative_eagle_topk": 4, "speculative_draft_model_revision": "v2"}
    server.pages = {"/model_info": {"model_path": TARGET}, "/server_info": SGLANG_INFO | changed}
    proof = verify(WANTED, await _detect(_config(server, EngineType.SGLANG)), "SGLang")
    assert proof["undeclared"] == ["eagle_topk", "draft_revision"]
    assert proof["engine_options"]["eagle_topk"] == 4
    assert proof["draft_revision"] == "v2"


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("num_speculative_tokens_per_batch_size", [[1, 2, 3], [3, 8, 1]]),
        ("rejection_sample_method", "fly"),
    ],
)
def test_vllm_settings_that_change_the_result_are_named(setting: str, value: object) -> None:
    speculative = VLLM_OBJECT["speculative_config"] | {setting: value}
    state = read_server_info({"vllm_config": VLLM_OBJECT | {"speculative_config": speculative}})

    assert verify(WANTED, state, "vLLM")["undeclared"] == [setting]


def test_the_answers_of_a_real_server() -> None:
    """Lines sent by vLLM 0.36.0 on 1 January 2027, with a draft model."""
    target, draft = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B"
    labels = f'engine="0",model_name="{target}"'
    name = "vllm:spec_decode_num_accepted_tokens"
    metrics = "\n".join(
        [
            f"# HELP {name}_total Number of accepted tokens.",
            f"{name}_total{{{labels}}} 0.0",
            f"{name}_created{{{labels}}} 1.7988662475321612e+09",
            *(f'{name}_per_pos_total{{{labels},position="{n}"}} 0.0' for n in range(3)),
            *(f'{name}_per_pos_created{{{labels},position="{n}"}} 1.79e+09' for n in range(3)),
            f'vllm:spec_decode_num_verified_tokens_per_pos_total{{{labels},position="9"}} 0.0',
        ]
    )
    text = (
        f"model='{target}', speculative_config=SpeculativeConfig(method='draft_model', "
        f"model='{draft}', num_spec_tokens=3), tokenizer='{target}', skip_tokenizer_init=False"
    )

    printed = read_server_info({"vllm_config": text})

    assert read_metrics(metrics).num_speculative_tokens == 3
    assert (printed.method, printed.draft_model, printed.num_speculative_tokens) == (
        "draft_model",
        draft,
        3,
    )
    assert printed.target_names == (target,)


def test_metrics_of_several_engines_count_each_position_once() -> None:
    both = VLLM_METRICS + COUNTERS.replace('engine="0"', 'engine="1"')
    assert read_metrics(both).num_speculative_tokens == 3


@pytest.mark.parametrize("params", [None, {}, {"speculative_decoding": {"enabled": False}}])
def test_a_run_without_speculative_settings_is_standard(params) -> None:
    assert parse_speculative_config(params) is None


@pytest.mark.parametrize(
    "broken", [5, {"enabled": True}, {"num_speculative_tokens": 0}, {"draft_model": None}]
)
def test_unreadable_settings_fail_instead_of_running_a_standard_benchmark(broken) -> None:
    good = {
        "enabled": True,
        "method": "eagle3",
        "target_model": TARGET,
        "draft_model": DRAFT,
        "num_speculative_tokens": 3,
    }
    raw = good | broken if isinstance(broken, dict) and "enabled" not in broken else broken
    with pytest.raises(EngineNotAvailableError):
        parse_speculative_config({"speculative_decoding": raw})


@pytest.fixture
def configure(add):
    """Attaches a speculative configuration to a job."""
    made: list[str] = []

    def attach(job_id: str, **change: object) -> None:
        settings = {
            "enabled": True,
            "method": "eagle3",
            "target_model": TARGET,
            "draft_model": DRAFT,
            "num_speculative_tokens": 3,
        } | change
        made.append(str(uuid.uuid4()))
        values = {
            "id": made[-1],
            "job": job_id,
            "params": json.dumps({"speculative_decoding": settings}),
        }
        with database.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO benchmark_configurations (id, name, batch_size, concurrency, "
                    "input_tokens, output_tokens, extra_params, created_at, updated_at) VALUES "
                    "(:id, 'speculative', 1, 1, 8, 8, CAST(:params AS JSONB), now(), now())"
                ),
                values,
            )
            conn.execute(
                text("UPDATE benchmark_jobs SET configuration_id = :id WHERE id = :job"), values
            )

    yield attach
    with database.begin() as conn:
        for configuration_id in made:
            conn.execute(
                text("DELETE FROM benchmark_configurations WHERE id = :id"),
                {"id": configuration_id},
            )


def test_the_worker_reads_the_settings_saved_with_the_job(add, configure) -> None:
    speculative, standard = add("benchmark_jobs"), add("benchmark_jobs")
    configure(speculative)
    job = benchmarks._load_job_row(speculative)
    assert job is not None and benchmarks.load_speculative_config(job) == WANTED
    job = benchmarks._load_job_row(standard)
    assert job is not None and benchmarks.load_speculative_config(job) is None


def _run_job(add, configure, url: str) -> dict:
    job_id = add("benchmark_jobs", status="queued")
    configure(job_id)
    with database.begin() as conn:
        conn.execute(
            text(
                "UPDATE inference_engines SET endpoint_url = :url WHERE id = "
                "(SELECT inference_engine_id FROM benchmark_jobs WHERE id = :id)"
            ),
            {"url": f"{url}/v1", "id": job_id},
        )
    benchmarks.run_benchmark_job(job_id)
    with database.connect() as conn:
        query = text(
            "SELECT j.status::text, j.error_message, r.hardware_metadata FROM benchmark_jobs j "
            "LEFT JOIN benchmark_results r ON r.job_id = j.id WHERE j.id = :id"
        )
        return dict(conn.execute(query, {"id": job_id}).mappings().one())


def test_a_job_saves_the_proof_with_its_result(add, configure, vllm: Server) -> None:
    row = _run_job(add, configure, vllm.url)
    assert row["status"] == "completed", row["error_message"]
    assert row["hardware_metadata"]["speculative_decoding"]["unconfirmed"] == [
        "method",
        "draft_model",
    ]


def test_a_job_fails_without_a_result_on_a_standard_server(add, configure, vllm: Server) -> None:
    vllm.pages["/metrics"] = 'vllm:num_requests_running{engine="0"} 0.0\n'
    row = _run_job(add, configure, vllm.url)
    assert row["status"] == "failed"
    assert "without speculative decoding" in row["error_message"]
    assert row["hardware_metadata"] is None
    assert vllm.posts == 0


async def test_detection_reports_an_unreachable_server_as_unknown() -> None:
    config = EngineConfig(EngineType.VLLM, "gone", endpoint_url="http://127.0.0.1:9", max_retries=0)
    found = await inference._run_detection(config)
    assert found["is_active"] is None and found["detail"]


async def test_detection_does_not_load_a_transformers_model() -> None:
    config = EngineConfig(EngineType.TRANSFORMERS, "local", model_path="org/never-downloaded")
    found = await inference._run_detection(config)
    assert found["is_active"] is None and "does not support it" in found["detail"]


async def test_detection_names_what_the_server_runs(vllm: Server) -> None:
    vllm.pages["/server_info"] = {"vllm_config": VLLM_OBJECT}
    found = await inference._run_detection(_config(vllm))
    assert (found["is_active"], found["method"], found["draft_model"]) == (True, "eagle3", DRAFT)
