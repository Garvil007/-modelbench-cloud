import pytest

from app.evaluation.metrics import (
    check_structure,
    consistency_score,
    exact_match,
    normalize_text,
    rouge_l_f1,
    score_response,
)
from app.evaluation.types import EvalExample, GeneratedResponse

SCHEMA = {
    "response_format": "json",
    "json_schema": {
        "type": "object",
        "required": ["age"],
        "properties": {"age": {"type": "integer"}},
    },
}


def example(**fields: object) -> EvalExample:
    return EvalExample(id="1", position=0, prompt="p", **fields)


def response(text: str | None, **fields: object) -> GeneratedResponse:
    return GeneratedResponse(example_id="1", position=0, text=text, **fields)


@pytest.mark.parametrize("value", ["Paris", " paris.\n", '"Paris"', "“Paris.”", "PARIS"])
def test_normalization_forgives_formatting(value: str) -> None:
    assert normalize_text(value) == "paris"


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("-5", "5"),
        ("5!", "5"),
        ("10²", "102"),
        ("f'", "f"),
        ('5"', "5"),
        ("The answer is Paris", "Paris"),
        ("", "Paris"),
    ],
)
def test_normalization_keeps_meaningful_differences(actual: str, expected: str) -> None:
    assert exact_match(actual, example(expected_output=expected)) is False


def test_exact_match_does_not_apply_without_expected_output() -> None:
    assert exact_match("x", example(reference_answer="x")) is None


@pytest.mark.parametrize(
    ("actual", "matches"),
    [
        ('{"b": [1, 2], "a": true}', True),
        ('{"a": 1, "b": [1, 2]}', False),  # true is not 1
        ('{"a": true, "b": [2, 1]}', False),
        ('{"a": true}', False),
        ("not json", False),
    ],
)
def test_json_examples_match_by_value(actual: str, matches: bool) -> None:
    target = example(
        expected_output='{"a": true, "b": [1, 2]}', metadata={"response_format": "json"}
    )
    assert exact_match(actual, target) is matches


@pytest.mark.parametrize(
    ("candidate", "reference", "score"),
    [
        ("the cat sat", "the cat sat", 1.0),
        # LCS "police the gunman" = 3 of 4 tokens on each side.
        ("police kill the gunman", "police killed the gunman", 0.75),
        # Order matters: LCS is 2, not 4.
        ("the gunman kill police", "police kill the gunman", 0.5),
        # P = 2/2, R = 2/4.
        ("the gunman", "police kill the gunman", 2 / 3),
        ("Été chaud", "été CHAUD", 1.0),
        ("nothing shared", "police kill", 0.0),
        ("", "police kill", 0.0),
    ],
)
def test_rouge_l_known_values(candidate: str, reference: str, score: float) -> None:
    assert rouge_l_f1(candidate, reference) == pytest.approx(score)


def test_rouge_l_is_undefined_for_a_reference_without_words() -> None:
    assert rouge_l_f1("text", "?!") is None


def test_consistency() -> None:
    assert consistency_score(["one"]) is None
    assert consistency_score(["same text", "same text"]) == 1.0
    assert consistency_score(["", ""]) == 1.0
    # Pairs score 1, 0 and 0.
    assert consistency_score(["a b", "a b", "c d"]) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        ('{"age": 3}', True),
        ('  {"age": 3}\n', True),
        ('{"age": "3"}', False),
        ("{}", False),
        ('```json\n{"age": 3}\n```', False),
        ('Sure! {"age": 3}', False),
        ('{"age": NaN}', False),
        pytest.param("[" * 100_000, False, id="deeply-nested"),
    ],
)
def test_structure_is_checked_strictly(text: str, valid: bool) -> None:
    result, error = check_structure(text, SCHEMA)
    assert result is valid
    assert (error is None) is valid


def test_structure_check_never_fetches_remote_references() -> None:
    metadata = {"json_schema": {"$ref": "http://127.0.0.1:9/schema.json"}}
    result, error = check_structure("{}", metadata)
    assert result is None
    assert "Could not check" in error


def test_endlessly_recursive_schema_is_reported_instead_of_crashing() -> None:
    result, error = check_structure("{}", {"json_schema": {"$ref": "#"}})
    assert result is None
    assert "Could not check" in error


@pytest.mark.parametrize(
    ("fields", "text", "outcome", "reasons"),
    [
        ({"expected_output": "4"}, "4", "passed", []),
        ({"expected_output": "4"}, "5", "failed", ["exact_match_failed"]),
        ({"metadata": SCHEMA}, "no", "failed", ["invalid_structure"]),
        ({}, " ", "failed", ["empty_response"]),
        ({}, "free text", "unscored", []),
        # Zero overlap with the reference is not, by itself, a failure.
        ({"reference_answer": "water falls"}, "unrelated", "unscored", []),
    ],
)
def test_outcome_uses_only_deterministic_checks(
    fields: dict, text: str, outcome: str, reasons: list[str]
) -> None:
    scored = score_response(example(**fields), response(text))
    assert (scored.outcome, scored.failure_reasons) == (outcome, reasons)


def test_generation_error_has_no_metrics() -> None:
    scored = score_response(example(expected_output="4"), response(None, error="Timeout"))
    assert (scored.outcome, scored.metrics) == ("error", {})
