from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# A small, fixed set of factual prompts with keywords expected in a
# correct answer. This is a lightweight, deterministic proxy for output
# quality -- not a substitute for a full evaluation harness -- used only to
# show whether a quantization method visibly degrades correctness relative
# to the others in the same comparison. Every prompt is answerable in a
# short completion so it stays cheap to run once per method.
QUALITY_EVAL_SET: list[dict] = [
    {"prompt": "What is the capital of France? Answer in one word.", "keywords": ["paris"]},
    {"prompt": "What is 12 plus 7? Answer with just the number.", "keywords": ["19"]},
    {
        "prompt": "Complete the sentence: The sky is usually this color:",
        "keywords": ["blue"],
    },
    {
        "prompt": "What is the chemical symbol for water? Answer with just the symbol.",
        "keywords": ["h2o", "h₂o"],
    },
    {
        "prompt": "How many days are in a week? Answer with just the number.",
        "keywords": ["7", "seven"],
    },
]


@dataclass(frozen=True)
class QualityEvalOutcome:
    score: float
    per_prompt: list[dict]


def _contains_word(text: str, keyword: str) -> bool:
    """Whole words only, so that "17" is not a correct answer to "7"."""
    return re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", text) is not None


def score_quality(generations: Sequence[str | None]) -> QualityEvalOutcome:
    """Scores a list of generated answers (same order as QUALITY_EVAL_SET,
    None where generation failed, which counts as a miss) by whether any
    expected keyword appears as a whole word, case-insensitively. Score is
    the fraction of prompts matched -- a simple, auditable proxy, not a
    claim of general output quality."""
    per_prompt = []
    matched = 0
    for item, text in zip(QUALITY_EVAL_SET, generations, strict=False):
        lowered = (text or "").lower()
        hit = any(_contains_word(lowered, keyword) for keyword in item["keywords"])
        matched += int(hit)
        per_prompt.append({"prompt": item["prompt"], "answer": text, "matched": hit})
    score = matched / len(QUALITY_EVAL_SET) if QUALITY_EVAL_SET else 0.0
    return QualityEvalOutcome(score=score, per_prompt=per_prompt)
