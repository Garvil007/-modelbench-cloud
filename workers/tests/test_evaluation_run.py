"""Runs evaluations against a real mock vLLM server over HTTP. The task tests
also need a migrated database and are skipped when there isn't one."""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from sqlalchemy import create_engine as create_sql_engine
from sqlalchemy import inspect, text
from sqlalchemy.exc import OperationalError

from app.core.config import get_worker_settings
from app.engines import EngineConfig, EngineNotAvailableError, EngineType
from app.evaluation.embedding import EmbedderUnavailableError
from app.evaluation.runner import WARMUP_PROMPT, generate_responses
from app.evaluation.types import EvalExample, EvalSettings
from app.tasks import evaluations

ANSWERS = {
    "capital": "Paris.",
    "sum": "5",
    "json": '{"age": 34}',
    "nul": "a\x00b\ud800",
}


class _MockVLLMHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, fmt, *args):  # noqa: A002
        pass

    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._reply(200, {"data": [{"id": "mock-model"}]})

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(request)
        prompt = request["messages"][0]["content"]
        if prompt == "broken":
            self._reply(400, {"error": "bad request"})
            return
        if "You are grading" in prompt:
            content = '{"score": 4, "rationale": "ok"}'
        elif prompt == "flaky" and request["seed"] == 43:
            self._reply(400, {"error": "bad request"})
            return
        elif prompt == "sampled":
            content = f"answer for seed {request['seed']}"
        else:
            content = ANSWERS.get(prompt, "hi")
        choice = {"message": {"content": content}, "finish_reason": "stop"}
        self._reply(200, {"choices": [choice], "usage": {"completion_tokens": 3}})


@pytest.fixture
def server_url():
    _MockVLLMHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def make_examples(*prompts: str) -> list[EvalExample]:
    return [EvalExample(id=p, position=i, prompt=p) for i, p in enumerate(prompts)]


async def run_generation(url: str, examples, settings=None, should_cancel=lambda: False):
    config = EngineConfig(engine_type=EngineType.VLLM, name="mock", endpoint_url=url)
    responses = []
    environment, _ = await generate_responses(
        config,
        examples,
        settings or EvalSettings(),
        on_response=responses.append,
        should_cancel=should_cancel,
    )
    return environment, responses


async def test_one_failing_example_does_not_stop_the_run(server_url) -> None:
    environment, responses = await run_generation(
        server_url, make_examples("capital", "broken", "sum")
    )

    assert [r.text for r in responses] == ["Paris.", None, "5"]
    assert "400" in responses[1].error
    assert responses[0].latency_ms > 0
    assert responses[0].tokens_generated == 3
    assert environment["served_model"] == "mock-model"
    assert environment["prompt_format"] == "chat_template"
    assert environment["quantization_applied"] is False


async def test_settings_reach_the_engine_and_each_sample_gets_its_own_seed(server_url) -> None:
    settings = EvalSettings(temperature=0.5, top_p=0.9, seed=7, consistency_samples=3)

    _, responses = await run_generation(server_url, make_examples("sampled"), settings)

    warmup, *measured = _MockVLLMHandler.requests
    assert warmup["messages"][0]["content"] == WARMUP_PROMPT
    assert [r["seed"] for r in measured] == [7, 8, 9]
    assert {(r["temperature"], r["top_p"]) for r in measured} == {(0.5, 0.9)}
    assert responses[0].text == "answer for seed 7"
    assert responses[0].extra_samples == ["answer for seed 8", "answer for seed 9"]


async def test_failed_repeat_sample_keeps_the_measured_response(server_url) -> None:
    settings = EvalSettings(consistency_samples=3)
    _, responses = await run_generation(server_url, make_examples("flaky"), settings)
    assert (responses[0].text, responses[0].error) == ("hi", None)
    assert responses[0].extra_samples == ["hi"]


async def test_cancellation_stops_before_the_next_example(server_url) -> None:
    answers = iter([False, True])
    _, responses = await run_generation(
        server_url, make_examples("capital", "sum"), should_cancel=lambda: next(answers)
    )
    assert len(responses) == 1


async def test_unusable_engine_raises_instead_of_scoring_nothing() -> None:
    with pytest.raises(EngineNotAvailableError):
        await run_generation("", make_examples("capital"))


def _database_ready() -> bool:
    probe = create_sql_engine(
        get_worker_settings().database_url, connect_args={"connect_timeout": 2}
    )
    try:
        return inspect(probe).has_table("evaluation_runs")
    except OperationalError:
        return False
    finally:
        probe.dispose()


@pytest.fixture
def seeded_run(server_url):
    if not _database_ready():
        pytest.skip("needs a database migrated to head")
    ids = {name: str(uuid.uuid4()) for name in ("model", "engine", "dataset", "run")}
    examples = [
        ("capital", "Paris", None, None),
        ("sum", "4", None, None),
        ("json", None, None, {"json_schema": {"type": "object", "required": ["age"]}}),
        ("nul", None, "reference text", None),
        ("broken", "x", None, None),
    ]
    with evaluations.engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO models (id, name, provider, source) VALUES (:id, :id, 't', 'manual')"
            ),
            {"id": ids["model"]},
        )
        conn.execute(
            text(
                "INSERT INTO inference_engines (id, name, engine_type, endpoint_url, dtype, "
                "device, timeout_seconds, max_retries, is_active) "
                "VALUES (:id, :id, 'vllm', :url, 'auto', 'auto', 10, 1, false)"
            ),
            {"id": ids["engine"], "url": server_url},
        )
        conn.execute(
            text(
                "INSERT INTO evaluation_datasets (id, name, content_sha256, example_count, "
                "expected_output_count, reference_answer_count, structured_count) "
                "VALUES (:id, :id, 'x', 5, 3, 1, 1)"
            ),
            {"id": ids["dataset"]},
        )
        for position, (prompt, expected, reference, metadata) in enumerate(examples):
            conn.execute(
                text(
                    "INSERT INTO evaluation_examples (id, dataset_id, position, prompt, "
                    "expected_output, reference_answer, metadata) VALUES (:id, :dataset, "
                    ":position, :prompt, :expected, :reference, CAST(:metadata AS JSONB))"
                ),
                {
                    "id": str(uuid.uuid4()),
                    "dataset": ids["dataset"],
                    "position": position,
                    "prompt": prompt,
                    "expected": expected,
                    "reference": reference,
                    "metadata": json.dumps(metadata) if metadata else None,
                },
            )
        conn.execute(
            text(
                "INSERT INTO evaluation_runs (id, model_id, inference_engine_id, dataset_id, "
                "judge_engine_id, temperature, top_p, max_output_tokens, seed, "
                "consistency_samples, semantic_enabled, status, total_examples) VALUES "
                "(:run, :model, :engine, :dataset, :engine, 0, 1, 16, 42, 1, true, 'queued', 5)"
            ),
            ids,
        )
    yield ids["run"]
    with evaluations.engine.begin() as conn:
        for table, key in (
            ("models", "model"),
            ("inference_engines", "engine"),
            ("evaluation_datasets", "dataset"),
        ):
            conn.execute(text(f"DELETE FROM {table} WHERE id = :id"), {"id": ids[key]})


def _fetch(run_id: str) -> tuple[dict, list[dict]]:
    with evaluations.engine.connect() as conn:
        rows = conn.execute(
            text("SELECT * FROM evaluation_responses WHERE run_id = :id ORDER BY position"),
            {"id": run_id},
        ).mappings()
        return evaluations._load_run(run_id), [dict(row) for row in rows]


def _no_embedder(model_name: str) -> None:
    raise EmbedderUnavailableError("offline")


def test_task_saves_responses_scores_and_summary(seeded_run, monkeypatch) -> None:
    monkeypatch.setattr(evaluations, "FastEmbedEmbedder", _no_embedder)

    evaluations.run_evaluation(seeded_run)

    run, responses = _fetch(seeded_run)
    assert run["status"] == "completed", run["error_message"]
    assert run["completed_examples"] == 5
    assert run["current_phase"] is None
    assert [r["outcome"] for r in responses] == ["passed", "failed", "passed", "unscored", "error"]
    assert responses[1]["failure_reasons"] == ["exact_match_failed"]
    assert responses[3]["response_text"] == "ab?"  # NUL and surrogate made storable
    assert responses[0]["judge"]["score"] == 4
    assert responses[4]["judge"] is None
    assert run["summary"]["metrics"]["exact_match"] == {"mean": 0.5, "n": 2}
    assert run["summary"]["metrics"]["semantic_similarity"]["n"] == 0
    assert run["environment"]["embedding"] == {"status": "unavailable", "reason": "offline"}
    assert run["environment"]["judge"]["served_model"] == "mock-model"

    # A redelivered task must not duplicate or rerun anything.
    evaluations.run_evaluation(seeded_run)
    assert len(_fetch(seeded_run)[1]) == 5


def test_task_keeps_cancellation_that_arrives_mid_run(seeded_run, monkeypatch) -> None:
    save = evaluations._save_response

    def cancel_after_first(run_id, generated) -> None:
        save(run_id, generated)
        with evaluations.engine.begin() as conn:
            conn.execute(
                text("UPDATE evaluation_runs SET status = 'cancelled' WHERE id = :id"),
                {"id": run_id},
            )

    monkeypatch.setattr(evaluations, "_save_response", cancel_after_first)

    evaluations.run_evaluation(seeded_run)

    run, responses = _fetch(seeded_run)
    assert run["status"] == "cancelled"
    assert run["summary"] is None
    assert len(responses) == 1


def test_task_records_why_an_unreachable_engine_failed(seeded_run) -> None:
    with evaluations.engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE inference_engines SET endpoint_url = 'http://127.0.0.1:9' WHERE id = "
                "(SELECT inference_engine_id FROM evaluation_runs WHERE id = :id)"
            ),
            {"id": seeded_run},
        )

    evaluations.run_evaluation(seeded_run)

    run, responses = _fetch(seeded_run)
    assert run["status"] == "failed"
    assert run["error_message"].startswith("EngineConnectionError")
    assert responses == []


class WorkerDied(BaseException):
    """Not an Exception, so the task cannot handle it, like a killed process."""


def _interrupt_after(run_id: str, responses: int, monkeypatch: pytest.MonkeyPatch) -> None:
    save = evaluations._save_response
    saved: list[str] = []

    def die(run: str, generated) -> None:
        if len(saved) == responses:
            raise WorkerDied
        save(run, generated)
        saved.append(generated.example_id)

    with monkeypatch.context() as patch:
        patch.setattr(evaluations, "_save_response", die)
        with pytest.raises(WorkerDied):
            evaluations.run_evaluation(run_id)
    with evaluations.engine.begin() as conn:
        conn.execute(
            text("UPDATE evaluation_runs SET status = 'queued' WHERE id = :id"), {"id": run_id}
        )


def test_an_interrupted_run_continues_with_the_next_example(seeded_run, monkeypatch) -> None:
    monkeypatch.setattr(evaluations, "FastEmbedEmbedder", _no_embedder)
    _interrupt_after(seeded_run, 2, monkeypatch)
    before = _fetch(seeded_run)[1]
    _MockVLLMHandler.requests = []

    evaluations.run_evaluation(seeded_run)

    run, responses = _fetch(seeded_run)
    assert (run["status"], run["attempt"]) == ("completed", 2), run["error_message"]
    assert run["completed_examples"] == 5
    assert run["environment"]["attempts"] == 2
    assert [r["outcome"] for r in responses] == ["passed", "failed", "passed", "unscored", "error"]
    assert [r["id"] for r in responses[:2]] == [r["id"] for r in before]
    prompts = [r["messages"][0]["content"] for r in _MockVLLMHandler.requests]
    assert not {"capital", "sum"} & set(prompts)


def test_an_interrupted_run_does_not_continue_with_another_model(seeded_run, monkeypatch) -> None:
    """Averaging the answers of two models would describe neither of them."""
    monkeypatch.setattr(evaluations, "FastEmbedEmbedder", _no_embedder)
    _interrupt_after(seeded_run, 2, monkeypatch)
    monkeypatch.setattr(
        _MockVLLMHandler, "do_GET", lambda self: self._reply(200, {"data": [{"id": "other"}]})
    )

    evaluations.run_evaluation(seeded_run)

    run, responses = _fetch(seeded_run)
    assert run["status"] == "failed"
    assert "served_model was mock-model and is other" in run["error_message"]
    assert run["summary"] is None
    assert len(responses) == 2
