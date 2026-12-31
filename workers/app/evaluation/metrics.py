"""Deterministic scorers.

Each returns None when the metric does not apply to an example, so an
inapplicable metric is never averaged in as a zero.

Bump SCORER_VERSION whenever a change here can alter a score: runs record it,
and comparisons warn when the two versions differ.
"""

from __future__ import annotations

import json
import re
import unicodedata
from itertools import combinations

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, best_match
from referencing import Registry
from referencing.exceptions import Unresolvable

from app.evaluation.time_limit import CheckTimeoutError, time_limit
from app.evaluation.types import EvalExample, GeneratedResponse, ScoredResponse

SCHEMA_CHECK_SECONDS = 5

SCORER_VERSION = "1"

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"\w+")
_QUOTE_PAIRS = {'""', "''", "``", "“”", "‘’"}
_TRAILING_PUNCTUATION = "."


def normalize_text(value: str) -> str:
    """Forgives case, whitespace, enclosing quotes and a trailing
    period. Other symbols are kept: "-5" and "5!" must not equal "5"."""
    result = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", value)).strip()
    result = result.rstrip(_TRAILING_PUNCTUATION)
    if len(result) >= 2 and result[0] + result[-1] in _QUOTE_PAIRS:
        result = result[1:-1].rstrip(_TRAILING_PUNCTUATION)
    return result.strip().casefold()


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def parse_strict_json(value: str) -> object:
    """json.loads, minus the NaN/Infinity extensions Python allows."""
    return json.loads(value, parse_constant=_reject_constant)


def _json_equal(left: object, right: object) -> bool:
    # Python treats True == 1; JSON does not.
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right


def expects_json(metadata: dict) -> bool:
    return metadata.get("response_format") == "json" or "json_schema" in metadata


def exact_match(response: str, example: EvalExample) -> bool | None:
    if example.expected_output is None:
        return None
    if expects_json(example.metadata):
        try:
            return _json_equal(
                parse_strict_json(response), parse_strict_json(example.expected_output)
            )
        except (ValueError, RecursionError):
            return False
    return normalize_text(response) == normalize_text(example.expected_output)


def _lcs_length(left: list[str], right: list[str]) -> int:
    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right):
            current.append(
                previous[index] + 1 if token == other else max(previous[index + 1], current[index])
            )
        previous = current
    return previous[-1]


def rouge_l_f1(response: str, reference: str) -> float | None:
    """ROUGE-L F1 (beta=1) over casefolded Unicode word tokens, unstemmed.
    None when the reference has no word tokens."""
    reference_tokens = _WORD.findall(reference.casefold())
    if not reference_tokens:
        return None
    response_tokens = _WORD.findall(response.casefold())
    if not response_tokens:
        return 0.0
    lcs = _lcs_length(response_tokens, reference_tokens)
    return 2 * lcs / (len(response_tokens) + len(reference_tokens))


def consistency_score(samples: list[str]) -> float | None:
    """Mean pairwise ROUGE-L F1 between repeated samples of one prompt.
    Measures stability only: a model can be consistently wrong."""
    if len(samples) < 2:
        return None
    pairs = list(combinations(samples, 2))
    # Identical samples agree even when they contain no word tokens.
    scores = [1.0 if a == b else (rouge_l_f1(a, b) or 0.0) for a, b in pairs]
    return sum(scores) / len(scores)


def check_structure(response: str, metadata: dict) -> tuple[bool | None, str | None]:
    """Strict check: the whole response must parse, so JSON wrapped in prose
    or a code fence is invalid, as it would be for a program consuming it."""
    if not expects_json(metadata):
        return None, None
    try:
        parsed = parse_strict_json(response)
    except (ValueError, RecursionError) as exc:
        return False, f"Not valid JSON: {exc}"[:500]

    schema = metadata.get("json_schema")
    if schema is None:
        return True, None
    try:
        Draft202012Validator.check_schema(schema)
        # An explicit empty registry stops jsonschema from fetching remote $refs.
        validator = Draft202012Validator(schema, registry=Registry())
        with time_limit(SCHEMA_CHECK_SECONDS):
            error = best_match(validator.iter_errors(parsed))
    except CheckTimeoutError:
        return None, "Could not check json_schema: it took too long, probably a costly pattern"
    except (SchemaError, Unresolvable, RecursionError) as exc:
        return None, f"Could not check json_schema: {exc}"[:500]
    if error is None:
        return True, None
    return False, f"Schema violation at {error.json_path}: {error.message}"[:500]


def score_response(example: EvalExample, generated: GeneratedResponse) -> ScoredResponse:
    """Scores one response. Only deterministic checks can pass or fail an
    example; similarity scores never do, since a fluent wrong answer can
    score high and a correct paraphrase can score low."""
    if generated.error is not None or generated.text is None:
        return ScoredResponse(metrics={}, outcome="error", failure_reasons=["generation_error"])

    text = generated.text
    matched = exact_match(text, example)
    structured_valid, structure_error = check_structure(text, example.metadata)
    reference = example.similarity_reference

    reasons = []
    if not text.strip():
        reasons.append("empty_response")
    if matched is False:
        reasons.append("exact_match_failed")
    if structured_valid is False:
        reasons.append("invalid_structure")

    if reasons:
        outcome = "failed"
    elif matched is None and structured_valid is None:
        outcome = "unscored"
    else:
        outcome = "passed"

    return ScoredResponse(
        metrics={
            "exact_match": matched,
            "structured_valid": structured_valid,
            "structure_error": structure_error,
            "rouge_l": rouge_l_f1(text, reference) if reference else None,
            "semantic_similarity": None,
            "consistency": consistency_score([text, *generated.extra_samples]),
            "output_chars": len(text),
            "output_words": len(text.split()),
        },
        outcome=outcome,
        failure_reasons=reasons,
    )
