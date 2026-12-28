import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text

from app.celery_app import celery_app
from app.core.config import get_worker_settings
from app.db import engine
from app.evaluation.embedding import (
    Embedder,
    EmbedderUnavailableError,
    FastEmbedEmbedder,
    semantic_similarities,
)
from app.evaluation.judge import JudgeVerdict
from app.evaluation.metrics import SCORER_VERSION, score_response
from app.evaluation.runner import generate_responses, judge_responses
from app.evaluation.summary import summarize
from app.evaluation.types import EvalExample, EvalSettings, GeneratedResponse, ScoredResponse
from app.tasks.benchmarks import _load_engine_row, _now, hardware_metadata
from app.tasks.inference import build_engine_config

logger = logging.getLogger("app.evaluations")

# Any other status means the run was cancelled or this is a redelivered task.
STARTABLE_STATUSES = {"pending", "queued"}


@dataclass(frozen=True)
class _ScoredExample:
    example: EvalExample
    generated: GeneratedResponse
    scored: ScoredResponse
    judge: dict | None = field(default=None)


def _json(value: object) -> str:
    """Postgres JSONB rejects NUL and lone surrogates, which models can emit."""
    return json.dumps(_clean(value))


def _clean(value: object) -> object:
    if isinstance(value, str):
        return value.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _load_run(run_id: str) -> dict | None:
    with engine.connect() as conn:
        row = (
            conn.execute(text("SELECT * FROM evaluation_runs WHERE id = :id"), {"id": run_id})
            .mappings()
            .first()
        )
    return dict(row) if row else None


def _load_examples(dataset_id: str) -> list[EvalExample]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT id, position, prompt, expected_output, reference_answer, metadata "
                "FROM evaluation_examples WHERE dataset_id = :id ORDER BY position"
            ),
            {"id": dataset_id},
        ).mappings()
        return [
            EvalExample(**{**row, "id": str(row["id"]), "metadata": row["metadata"] or {}})
            for row in rows
        ]


def _is_cancelled(run_id: str) -> bool:
    with engine.connect() as conn:
        status = conn.execute(
            text("SELECT status FROM evaluation_runs WHERE id = :id"), {"id": run_id}
        ).scalar_one_or_none()
    return status in (None, "cancelled")


def _update_run(run_id: str, **columns: object) -> None:
    """Never overwrites a cancellation that landed while the run was working."""
    assignments = ", ".join(f"{name} = :{name}" for name in columns)
    with engine.begin() as conn:
        conn.execute(
            text(
                f"UPDATE evaluation_runs SET {assignments}, updated_at = now() "
                "WHERE id = :id AND status <> 'cancelled'"
            ),
            {**columns, "id": run_id},
        )


def _save_response(run_id: str, generated: GeneratedResponse) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO evaluation_responses (
                    id, run_id, example_id, position, response_text, extra_samples,
                    latency_ms, tokens_generated, finish_reason, error, outcome,
                    failure_reasons, metrics
                ) VALUES (
                    :id, :run_id, :example_id, :position, :text, CAST(:samples AS JSONB),
                    :latency_ms, :tokens, :finish_reason, :error, :outcome,
                    '[]'::jsonb, '{}'::jsonb
                )
                """
            ),
            {
                "id": str(uuid.uuid4()),
                "run_id": run_id,
                "example_id": generated.example_id,
                "position": generated.position,
                "text": _clean(generated.text),
                "samples": _json(generated.extra_samples),
                "latency_ms": generated.latency_ms,
                "tokens": generated.tokens_generated,
                "finish_reason": generated.finish_reason,
                "error": _clean(generated.error),
                "outcome": "error" if generated.error else "unscored",
            },
        )
        conn.execute(
            text(
                "UPDATE evaluation_runs SET completed_examples = completed_examples + 1 "
                "WHERE id = :id"
            ),
            {"id": run_id},
        )


def _save_scores(run_id: str, items: list[_ScoredExample]) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE evaluation_responses SET outcome = :outcome, "
                "failure_reasons = CAST(:reasons AS JSONB), metrics = CAST(:metrics AS JSONB) "
                "WHERE run_id = :run_id AND example_id = :example_id"
            ),
            [
                {
                    "run_id": run_id,
                    "example_id": item.example.id,
                    "outcome": item.scored.outcome,
                    "reasons": _json(item.scored.failure_reasons),
                    "metrics": _json(item.scored.metrics),
                }
                for item in items
            ],
        )


def _save_verdict(run_id: str, example_id: str, verdict: JudgeVerdict) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE evaluation_responses SET judge = CAST(:judge AS JSONB) "
                "WHERE run_id = :run_id AND example_id = :example_id"
            ),
            {"run_id": run_id, "example_id": example_id, "judge": _json(verdict.as_dict())},
        )


def _add_semantic_similarity(
    items: list[_ScoredExample], embedder: Embedder
) -> list[_ScoredExample]:
    pairs = {
        item.example.id: (item.generated.text, item.example.similarity_reference)
        for item in items
        if item.generated.text is not None and item.example.similarity_reference
    }
    scores = dict(zip(pairs, semantic_similarities(embedder, list(pairs.values())), strict=True))
    return [
        (
            _ScoredExample(
                item.example,
                item.generated,
                ScoredResponse(
                    metrics={**item.scored.metrics, "semantic_similarity": scores[item.example.id]},
                    outcome=item.scored.outcome,
                    failure_reasons=item.scored.failure_reasons,
                ),
            )
            if item.example.id in scores
            else item
        )
        for item in items
    ]


def _score(run: dict, items: list[_ScoredExample]) -> tuple[list[_ScoredExample], dict]:
    """Adds semantic similarity when possible. If the embedding model can't be
    loaded the metric stays null and the run records why."""
    if not run["semantic_enabled"]:
        return items, {"status": "disabled"}
    if not any(item.example.similarity_reference for item in items):
        return items, {"status": "not_applicable"}
    try:
        embedder = FastEmbedEmbedder(get_worker_settings().evaluation_embedding_model)
    except EmbedderUnavailableError as exc:
        logger.warning("Semantic similarity skipped: %s", exc)
        return items, {"status": "unavailable", "reason": str(exc)}
    return _add_semantic_similarity(items, embedder), {"status": "ok", **embedder.describe()}


def _judge(run: dict, items: list[_ScoredExample]) -> tuple[list[_ScoredExample], dict]:
    if run["judge_engine_id"] is None:
        return items, {"status": "disabled"}
    run_id = str(run["id"])
    verdicts: dict[str, dict] = {}

    def on_verdict(example_id: str, verdict: JudgeVerdict) -> None:
        _save_verdict(run_id, example_id, verdict)
        verdicts[example_id] = verdict.as_dict()

    try:
        judge_row = _load_engine_row(str(run["judge_engine_id"]))
        if judge_row is None:
            raise LookupError("Judge engine not found")
        description = asyncio.run(
            judge_responses(
                build_engine_config(judge_row),
                [(i.example, i.generated.text) for i in items if i.generated.text is not None],
                on_verdict=on_verdict,
                should_cancel=lambda: _is_cancelled(run_id),
            )
        )
    except Exception as exc:
        # The judge is optional; losing it must not lose the measured metrics.
        logger.exception("Judge failed for evaluation run %s", run_id)
        description = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:500]}
    return [
        _ScoredExample(i.example, i.generated, i.scored, verdicts.get(i.example.id)) for i in items
    ], description


def _summary_rows(items: list[_ScoredExample]) -> list[dict]:
    return [
        {
            "outcome": item.scored.outcome,
            "metrics": item.scored.metrics,
            "latency_ms": item.generated.latency_ms,
            "tokens_generated": item.generated.tokens_generated,
            "finish_reason": item.generated.finish_reason,
            "judge": item.judge,
        }
        for item in items
    ]


def _execute(run: dict) -> None:
    run_id = str(run["id"])
    engine_row = _load_engine_row(str(run["inference_engine_id"]))
    if engine_row is None:
        raise LookupError("Inference engine not found")
    config = build_engine_config(engine_row, quantization=run["quantization"])
    examples = _load_examples(str(run["dataset_id"]))
    generated: list[GeneratedResponse] = []

    def on_response(response: GeneratedResponse) -> None:
        _save_response(run_id, response)
        generated.append(response)

    environment, usage = asyncio.run(
        generate_responses(
            config,
            examples,
            EvalSettings(
                temperature=run["temperature"],
                top_p=run["top_p"],
                max_output_tokens=run["max_output_tokens"],
                seed=run["seed"],
                consistency_samples=run["consistency_samples"],
            ),
            on_response=on_response,
            should_cancel=lambda: _is_cancelled(run_id),
        )
    )
    if _is_cancelled(run_id):
        return

    _update_run(run_id, current_phase="scoring")
    items = [
        _ScoredExample(example, response, score_response(example, response))
        for example, response in zip(examples, generated, strict=True)
    ]
    items, embedding = _score(run, items)
    _save_scores(run_id, items)

    if run["judge_engine_id"] is not None:
        _update_run(run_id, current_phase="judging")
    items, judge = _judge(run, items)

    all_errored = all(response.error for response in generated)
    _update_run(
        run_id,
        status="failed" if all_errored else "completed",
        error_message=(
            f"Every example failed. First error: {generated[0].error}"[:1000]
            if all_errored
            else None
        ),
        current_phase=None,
        completed_at=_now(),
        summary=_json(summarize(_summary_rows(items))),
        environment=_json(
            {
                **environment,
                "scorer_version": SCORER_VERSION,
                "embedding": embedding,
                "judge": judge,
                "hardware": hardware_metadata(config, usage),
            }
        ),
    )


@celery_app.task(name="evaluations.run", bind=True)
def run_evaluation(self, run_id: str) -> None:
    """Generates and saves a response for every dataset example, then scores
    them. See docs/quality-evaluation.md for what each metric means."""
    run = _load_run(run_id)
    if run is None or run["status"] not in STARTABLE_STATUSES:
        return
    _update_run(run_id, status="running", current_phase="generating", started_at=_now())
    try:
        _execute(run)
    except Exception as exc:
        logger.exception("Evaluation run %s failed", run_id)
        _update_run(
            run_id,
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}"[:1000],
            current_phase=None,
            completed_at=_now(),
        )
