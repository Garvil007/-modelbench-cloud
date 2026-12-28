"""Embedding, judge and summary logic, using in-process fakes."""

import numpy as np
import pytest

from app.engines import GenerationResult
from app.evaluation.embedding import (
    EmbedderUnavailableError,
    FastEmbedEmbedder,
    semantic_similarities,
)
from app.evaluation.judge import judge_response, parse_verdict
from app.evaluation.summary import summarize
from app.evaluation.types import EvalExample


class LetterEmbedder:
    """Embeds text as counts of 'a' and 'b'."""

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        assert all(text.strip() for text in texts)
        return [np.array([text.count("a"), text.count("b")], dtype=float) for text in texts]

    def describe(self) -> dict:
        return {}


def test_semantic_similarity_keeps_pair_order_and_scores_blank_as_zero() -> None:
    pairs = [("a", "aa"), ("  ", "a"), ("a", "b"), ("ab", "a")]
    assert semantic_similarities(LetterEmbedder(), pairs) == pytest.approx([1, 0, 0, 0.5**0.5])
    assert semantic_similarities(LetterEmbedder(), [("", "a")]) == [0.0]


def test_unknown_embedding_model_is_reported_as_unavailable() -> None:
    with pytest.raises(EmbedderUnavailableError, match="no/such-model"):
        FastEmbedEmbedder("no/such-model")


@pytest.mark.parametrize(
    ("reply", "score"),
    [
        ('{"score": 4, "rationale": "Fine."}', 4),
        ('```json\n{"score": 1}\n```', 1),
        ('{"score": 6}', None),
        ('{"score": 4.5}', None),
        ('{"score": true}', None),
        ('{"score": "4"}', None),
        ("I would give this a 4", None),
        ("", None),
    ],
)
def test_judge_reply_is_parsed_or_rejected_but_never_guessed(reply: str, score: int | None) -> None:
    verdict = parse_verdict(reply)
    assert verdict.score == score
    assert (verdict.error is None) is (score is not None)


async def test_judge_sees_prompt_reference_and_response_and_survives_errors() -> None:
    class Judge:
        prompt = ""

        async def generate(self, request) -> GenerationResult:
            Judge.prompt = request.prompt
            if "boom" in request.prompt:
                raise ConnectionError("down")
            return GenerationResult('{"score": 5}', 1, "stop", 1.0)

    # Braces must survive prompt templating.
    target = EvalExample(id="1", position=0, prompt="Q {x}", reference_answer="REF")

    assert (await judge_response(Judge(), target, "ANSWER {y}")).score == 5
    assert all(part in Judge.prompt for part in ("Q {x}", "REF", "ANSWER {y}"))
    assert (await judge_response(Judge(), target, " ")).score == 1
    failed = await judge_response(Judge(), target, "boom")
    assert (failed.score, failed.error) == (None, "ConnectionError: down")


def test_summary_averages_only_applicable_examples_and_reports_coverage() -> None:
    def row(outcome: str, metrics: dict, latency: float | None, judge: dict | None) -> dict:
        return {
            "outcome": outcome,
            "metrics": metrics,
            "latency_ms": latency,
            "tokens_generated": None,
            "finish_reason": "length" if outcome == "failed" else "stop",
            "judge": judge,
        }

    summary = summarize(
        [
            row("passed", {"exact_match": True, "rouge_l": 1.0}, 10, {"score": 5}),
            row("failed", {"exact_match": False, "rouge_l": None}, 30, {"score": None}),
            row("unscored", {"exact_match": None, "rouge_l": 0.5}, 20, None),
            row("error", {}, None, None),
        ]
    )

    assert summary["outcomes"] == {"passed": 1, "failed": 1, "unscored": 1, "error": 1}
    assert summary["truncated"] == 1
    assert summary["metrics"]["exact_match"] == {"mean": 0.5, "n": 2}
    assert summary["metrics"]["rouge_l"] == {"mean": 0.75, "n": 2}
    assert summary["metrics"]["judge_score"] == {"mean": 5, "n": 1}
    assert summary["metrics"]["consistency"] == {"mean": None, "n": 0}
    assert summary["latency_ms"]["p50"] == 20
