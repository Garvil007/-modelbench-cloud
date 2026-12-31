import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text

from app.celery_app import celery_app
from app.core.config import get_worker_settings
from app.db import engine, retry_database
from app.engines import EngineConfig, ResourceUsage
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
from app.services.run_claims import RunClaim, claim_run
from app.tasks.benchmarks import _load_engine_row, _now, hardware_metadata
from app.tasks.inference import build_engine_config

logger = logging.getLogger("app.evaluations")

# If one of these changed while the run was interrupted, the responses before and
# after come from different setups and must not be averaged.
SAME_SETUP_KEYS = (
    "engine_type",
    "served_model",
    "device",
    "dtype",
    "prompt_format",
    "seed_applied",
    "quantization_applied",
)


class SetupChangedError(Exception):
    """An interrupted run cannot be continued with a different model or setup."""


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


def _load_responses(run_id: str) -> dict[str, GeneratedResponse]:
    """What an earlier worker already generated for this run, by example."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT example_id, position, response_text, latency_ms, tokens_generated, "
                "finish_reason, extra_samples, error FROM evaluation_responses WHERE run_id = :id"
            ),
            {"id": run_id},
        ).mappings()
        return {
            str(row["example_id"]): GeneratedResponse(
                example_id=str(row["example_id"]),
                position=row["position"],
                text=row["response_text"],
                latency_ms=row["latency_ms"],
                tokens_generated=row["tokens_generated"],
                finish_reason=row["finish_reason"],
                extra_samples=row["extra_samples"],
                error=row["error"],
            )
            for row in rows
        }


def _load_verdicts(run_id: str) -> dict[str, dict]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT example_id, judge FROM evaluation_responses "
                "WHERE run_id = :id AND judge IS NOT NULL"
            ),
            {"id": run_id},
        )
        return {str(example_id): judge for example_id, judge in rows}


_INSERT_RESPONSE = text(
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
    ON CONFLICT ON CONSTRAINT uq_evaluation_responses_run_example DO NOTHING
    """
)


def _save_response(run_id: str, generated: GeneratedResponse) -> None:
    values = {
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
    }

    def write() -> None:
        with engine.begin() as conn:
            if conn.execute(_INSERT_RESPONSE, values).rowcount == 0:
                return
            conn.execute(
                text(
                    "UPDATE evaluation_runs SET completed_examples = completed_examples + 1 "
                    "WHERE id = :id"
                ),
                {"id": run_id},
            )

    retry_database(write)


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


def _judge(
    claim: RunClaim, run: dict, items: list[_ScoredExample]
) -> tuple[list[_ScoredExample], dict]:
    if run["judge_engine_id"] is None:
        return items, {"status": "disabled"}
    run_id = claim.run_id
    verdicts = _load_verdicts(run_id)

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
                [
                    (i.example, i.generated.text)
                    for i in items
                    if i.generated.text is not None and i.example.id not in verdicts
                ],
                on_verdict=on_verdict,
                should_cancel=lambda: not claim.is_active(),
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


def _describe_changes(before: dict, now: dict) -> str | None:
    changed = [key for key in SAME_SETUP_KEYS if before.get(key) != now.get(key)]
    if not changed:
        return None
    details = ", ".join(f"{key} was {before.get(key)} and is {now.get(key)}" for key in changed)
    return f"The run was interrupted and cannot continue with a different setup: {details}"


def _generate(
    claim: RunClaim, run: dict, config: EngineConfig, examples: list[EvalExample]
) -> tuple[list[GeneratedResponse], dict, ResourceUsage]:
    """Generates what is still missing. Each response is saved at once, so a run
    whose worker died continues with the next example."""
    responses = _load_responses(claim.run_id)

    def on_ready(environment: dict) -> None:
        problem = _describe_changes(run["environment"] or {}, environment) if responses else None
        if problem:
            raise SetupChangedError(problem)
        claim.update(environment=_json(environment))

    def on_response(response: GeneratedResponse) -> None:
        _save_response(claim.run_id, response)
        responses[response.example_id] = response

    environment, usage = asyncio.run(
        generate_responses(
            config,
            [example for example in examples if example.id not in responses],
            EvalSettings(
                temperature=run["temperature"],
                top_p=run["top_p"],
                max_output_tokens=run["max_output_tokens"],
                seed=run["seed"],
                consistency_samples=run["consistency_samples"],
            ),
            on_ready=on_ready,
            on_response=on_response,
            should_cancel=lambda: not claim.is_active(),
        )
    )
    in_order = [responses[example.id] for example in examples if example.id in responses]
    return in_order, environment, usage


def _execute(claim: RunClaim, run: dict) -> None:
    engine_row = _load_engine_row(str(run["inference_engine_id"]))
    if engine_row is None:
        raise LookupError("Inference engine not found")
    config = build_engine_config(engine_row, quantization=run["quantization"])
    examples = _load_examples(str(run["dataset_id"]))
    generated, environment, usage = _generate(claim, run, config, examples)
    if not claim.update(current_phase="scoring"):
        return

    items = [
        _ScoredExample(example, response, score_response(example, response))
        for example, response in zip(examples, generated, strict=True)
    ]
    items, embedding = _score(run, items)
    if not claim.is_active():
        return
    _save_scores(claim.run_id, items)

    if run["judge_engine_id"] is not None:
        claim.update(current_phase="judging")
    items, judge = _judge(claim, run, items)

    all_errored = all(response.error for response in generated)
    claim.update(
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
                # Above 1 if the run was interrupted and continued.
                "attempts": claim.attempt,
            }
        ),
    )


@celery_app.task(name="evaluations.run", bind=True)
def run_evaluation(self, run_id: str) -> None:
    """Generates and saves a response for every dataset example, then scores
    them. See docs/quality-evaluation.md for what each metric means."""
    claim = claim_run("evaluation_runs", run_id)
    if claim is None:
        return
    try:
        claim.update(current_phase="generating")
        run = _load_run(run_id)
        if run is None:
            return
        _execute(claim, run)
    except Exception as exc:
        logger.exception("Evaluation run %s failed", run_id)
        claim.update(
            status="failed",
            error_message=f"{type(exc).__name__}: {exc}"[:1000],
            current_phase=None,
            completed_at=_now(),
        )
