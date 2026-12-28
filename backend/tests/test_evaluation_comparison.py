import pytest

from app.models.evaluation_tables import EvaluationRun
from app.services.evaluation_comparison import (
    COMPARED_METRICS,
    ExamplePair,
    compare_runs,
    sign_test_p_value,
)

ENVIRONMENT = {
    "prompt_format": "chat_template",
    "scorer_version": "1",
    "device": "cpu",
    "embedding": {"status": "ok", "model": "m", "backend": "b"},
    "judge": {"status": "ok", "engine_name": "j", "served_model": "j", "prompt_version": "1"},
    "hardware": {"platform": "linux", "cpu_count": 4},
}


def make_run(environment: dict | None = None, **settings: object) -> EvaluationRun:
    defaults = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_output_tokens": 64,
        "seed": 42,
        "consistency_samples": 1,
    }
    return EvaluationRun(
        **{**defaults, **settings}, environment={**ENVIRONMENT, **(environment or {})}
    )


def make_pair(
    outcome: str = "passed",
    baseline_outcome: str = "passed",
    values: dict | None = None,
    baseline_values: dict | None = None,
) -> ExamplePair:
    empty = {name: None for name, _ in COMPARED_METRICS}
    return ExamplePair(
        outcome=outcome,
        baseline_outcome=baseline_outcome,
        values=empty | (values or {}),
        baseline_values=empty | (baseline_values or {}),
        identical=False,
    )


def metric(result: dict, name: str) -> dict:
    return next(row for row in result["metrics"] if row["metric"] == name)


def test_sign_test_matches_known_values() -> None:
    assert sign_test_p_value(0, 0) == 1.0
    assert sign_test_p_value(5, 0) == pytest.approx(0.0625)
    assert sign_test_p_value(6, 0) == pytest.approx(0.03125)
    assert sign_test_p_value(8, 2) == pytest.approx(0.109375)
    assert sign_test_p_value(3, 3) == 1.0


def test_few_flips_are_counted_but_not_called_a_regression() -> None:
    pairs = [make_pair("failed", "passed")] * 3 + [make_pair()] * 10

    result = compare_runs(make_run(), make_run(), pairs)

    assert result["regressed"] == 3
    assert result["verdict"] == "no_clear_change"


@pytest.mark.parametrize(
    ("outcome", "baseline_outcome", "verdict"),
    [("failed", "passed", "regression"), ("passed", "failed", "fewer_failures")],
)
def test_consistent_flips_decide_the_verdict(
    outcome: str, baseline_outcome: str, verdict: str
) -> None:
    pairs = [make_pair(outcome, baseline_outcome)] * 8 + [make_pair()] * 10
    assert compare_runs(make_run(), make_run(), pairs)["verdict"] == verdict


def test_similarity_and_judge_gains_never_produce_a_verdict() -> None:
    pairs = [
        make_pair(
            "unscored",
            "unscored",
            {"semantic_similarity": 0.9 + i / 1000, "judge_score": 5.0 - i % 2},
            {"semantic_similarity": 0.2, "judge_score": 1.0},
        )
        for i in range(40)
    ]

    result = compare_runs(make_run(), make_run(), pairs)

    assert result["verdict"] == "no_deterministic_checks"
    assert result["p_value"] is None
    assert metric(result, "judge_score")["change"] == "higher"
    assert metric(result, "judge_score")["kind"] == "unvalidated_judge"
    assert metric(result, "semantic_similarity")["kind"] == "similarity_proxy"


def test_newly_empty_answers_are_a_regression_even_without_other_checks() -> None:
    pairs = [make_pair("failed", "unscored")] * 8 + [make_pair("unscored", "unscored")] * 5

    result = compare_runs(make_run(), make_run(), pairs)

    assert (result["verdict"], result["regressed"]) == ("regression", 8)
    assert result["checked_examples"] == 8


def test_generation_errors_are_reported_apart_from_quality() -> None:
    pairs = [make_pair("error", "passed")] * 10 + [make_pair()] * 5

    result = compare_runs(make_run(), make_run(), pairs)

    assert result["verdict"] == "more_errors"
    assert result["errors"] == 10
    assert result["checked_examples"] == 5
    assert result["regressed"] == 0


def test_means_use_only_examples_scored_in_both_runs() -> None:
    pairs = [
        make_pair(values={"rouge_l": 0.5}, baseline_values={"rouge_l": 1.0}),
        make_pair(values={"rouge_l": 1.0}, baseline_values={"rouge_l": None}),
    ]

    row = metric(compare_runs(make_run(), make_run(), pairs), "rouge_l")

    assert (row["pairs"], row["value"], row["baseline"]) == (1, 0.5, 1.0)
    assert row["change"] == "insufficient_data"


def test_interval_spanning_zero_is_no_clear_change() -> None:
    pairs = [
        make_pair(
            values={"rouge_l": 0.5 + (0.1 if i % 2 else -0.1)}, baseline_values={"rouge_l": 0.5}
        )
        for i in range(30)
    ]
    row = metric(compare_runs(make_run(), make_run(), pairs), "rouge_l")
    assert row["change"] == "no_clear_change"
    assert row["ci_low"] < 0 < row["ci_high"]


def test_metrics_from_different_instruments_are_not_compared() -> None:
    other = make_run(
        {
            "embedding": {"status": "ok", "model": "other", "backend": "b"},
            "judge": {**ENVIRONMENT["judge"], "served_model": "other"},
        }
    )
    scores = {"semantic_similarity": 0.5, "judge_score": 3.0}

    result = compare_runs(make_run(), other, [make_pair(values=scores, baseline_values=scores)])

    for name in scores:
        assert metric(result, name)["change"] == "not_comparable"
        assert metric(result, name)["delta"] is None


def test_warnings_name_each_confounder() -> None:
    baseline = make_run(
        {
            "served_model": "x",
            "prompt_format": "raw_text",
            "hardware": {"platform": "win", "cpu_count": 8},
        },
        temperature=0.7,
        max_output_tokens=128,
    )

    warnings = " ".join(compare_runs(make_run(), baseline, [])["warnings"])

    for expected in (
        "temperature",
        "max output tokens",
        "chat template",
        "latency",
        "random",
        "models",
    ):
        assert expected in warnings
    assert compare_runs(make_run(), make_run(), [])["warnings"] == []
