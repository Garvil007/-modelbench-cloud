"""Compares an evaluation run with a baseline run on the same dataset.

Everything is paired by example: a metric's means and delta only use examples
where both runs have a value. The verdict uses deterministic checks alone;
similarity and judge scores are reported as higher/lower, never as better.
"""

from dataclasses import dataclass
from math import comb, sqrt
from statistics import fmean, stdev

from app.models.evaluation_tables import EvaluationRun

SIGNIFICANCE = 0.05
Z_95 = 1.96
# Below this a normal-approximation interval on the mean difference is unreliable.
MIN_PAIRS_FOR_INTERVAL = 20

# (name, kind). `kind` tells a reader what the number can be used as evidence of.
COMPARED_METRICS = (
    ("exact_match", "deterministic"),
    ("structured_valid", "deterministic"),
    ("rouge_l", "similarity_proxy"),
    ("semantic_similarity", "similarity_proxy"),
    ("judge_score", "unvalidated_judge"),
    ("consistency", "behavior"),
    ("output_words", "behavior"),
    ("latency_ms", "performance"),
)

SETTING_LABELS = {
    "temperature": "temperature",
    "top_p": "top-p",
    "max_output_tokens": "max output tokens",
    "seed": "seed",
}


@dataclass(frozen=True)
class ExamplePair:
    outcome: str
    baseline_outcome: str
    values: dict[str, float | None]
    baseline_values: dict[str, float | None]
    identical: bool


def sign_test_p_value(losses: int, wins: int) -> float:
    """Exact two-sided sign test on the pairs that changed (McNemar's test)."""
    changed = losses + wins
    if changed == 0:
        return 1.0
    tail = sum(comb(changed, i) for i in range(min(losses, wins) + 1))
    return min(1.0, 2 * tail / 2**changed)


def _direction(delta: float) -> str:
    return "higher" if delta > 0 else "lower"


def _compare_checks(values: list[tuple[float, float]]) -> dict:
    wins = sum(value > base for value, base in values)
    losses = sum(value < base for value, base in values)
    significant = sign_test_p_value(losses, wins) < SIGNIFICANCE
    return {
        "change": _direction(wins - losses) if significant else "no_clear_change",
        "ci_low": None,
        "ci_high": None,
    }


def _compare_means(values: list[tuple[float, float]]) -> dict:
    if len(values) < MIN_PAIRS_FOR_INTERVAL:
        return {"change": "insufficient_data", "ci_low": None, "ci_high": None}
    differences = [value - base for value, base in values]
    delta = fmean(differences)
    margin = Z_95 * stdev(differences) / sqrt(len(differences))
    low, high = delta - margin, delta + margin
    change = "no_clear_change" if low <= 0 <= high else _direction(delta)
    return {"change": change, "ci_low": low, "ci_high": high}


def _compare_metric(name: str, kind: str, pairs: list[ExamplePair], blocked: str | None) -> dict:
    values = [
        (value, base)
        for pair in pairs
        if (value := pair.values[name]) is not None
        and (base := pair.baseline_values[name]) is not None
    ]
    row = {"metric": name, "kind": kind, "note": blocked}
    if blocked or not values:
        return row | {
            "pairs": 0,
            "value": None,
            "baseline": None,
            "delta": None,
            "change": "not_comparable" if blocked else "no_data",
            "ci_low": None,
            "ci_high": None,
        }
    mean = fmean(v for v, _ in values)
    baseline_mean = fmean(b for _, b in values)
    compare = _compare_checks if kind == "deterministic" else _compare_means
    return row | {
        "pairs": len(values),
        "value": mean,
        "baseline": baseline_mean,
        "delta": mean - baseline_mean,
        **compare(values),
    }


def _differs(run: dict, baseline: dict, *keys: str) -> bool:
    return any(run.get(key) != baseline.get(key) for key in keys)


def _blocked_metrics(run_env: dict, base_env: dict) -> dict[str, str]:
    """Metrics whose two values came from different measuring instruments."""
    blocked = {}
    embedding, base_embedding = run_env.get("embedding", {}), base_env.get("embedding", {})
    if embedding.get("status") == base_embedding.get("status") == "ok" and _differs(
        embedding, base_embedding, "model", "backend"
    ):
        blocked["semantic_similarity"] = "Runs used different embedding models"
    judge, base_judge = run_env.get("judge", {}), base_env.get("judge", {})
    if judge.get("status") == base_judge.get("status") == "ok" and _differs(
        judge, base_judge, "served_model", "engine_name", "prompt_version"
    ):
        blocked["judge_score"] = "Runs used different judges"
    return blocked


def comparability_warnings(run: EvaluationRun, baseline: EvaluationRun) -> list[str]:
    """Differences other than the one under test that could explain a change."""
    warnings = [
        f"Different {label}: {getattr(run, name)} vs {getattr(baseline, name)} (baseline)."
        for name, label in SETTING_LABELS.items()
        if getattr(run, name) != getattr(baseline, name)
    ]
    run_env, base_env = run.environment or {}, baseline.environment or {}
    if _differs(run_env, base_env, "served_model"):
        warnings.append(
            f"The engines reported different models: {run_env.get('served_model')} vs "
            f"{base_env.get('served_model')} (baseline). Check that they are builds of the "
            "same model."
        )
    if _differs(run_env, base_env, "prompt_format"):
        warnings.append(
            "Different prompt formatting: one engine applies the model's chat template and the "
            "other sends raw text, so the models did not see identical input."
        )
    if _differs(run_env, base_env, "scorer_version"):
        warnings.append("Scored by different scorer versions.")
    hardware, base_hardware = run_env.get("hardware", {}), base_env.get("hardware", {})
    if _differs(hardware, base_hardware, "platform", "cpu_count") or _differs(
        run_env, base_env, "device"
    ):
        warnings.append("Different worker hardware or device: latency is not comparable.")
    if run.temperature > 0 or baseline.temperature > 0:
        warnings.append("Sampling was on (temperature > 0), so some differences are random.")
    return warnings


def _is_significant(losses: int, wins: int) -> bool:
    return sign_test_p_value(losses, wins) < SIGNIFICANCE


def _verdict(regressed: int, fixed: int, checked: int, new_errors: int, recovered: int) -> str:
    if regressed > fixed and _is_significant(regressed, fixed):
        return "regression"
    # Ranks above any good news: checks on the survivors can't offset lost answers.
    if new_errors > recovered and _is_significant(new_errors, recovered):
        return "more_errors"
    if checked == 0:
        return "no_deterministic_checks"
    return "fewer_failures" if _is_significant(regressed, fixed) else "no_clear_change"


def compare_runs(run: EvaluationRun, baseline: EvaluationRun, pairs: list[ExamplePair]) -> dict:
    # An unscored example can still fail by coming back empty, so "unscored" to
    # "failed" is a regression. Two unscored responses carry no evidence.
    checked = [
        pair
        for pair in pairs
        if "error" not in (pair.outcome, pair.baseline_outcome)
        and (pair.outcome, pair.baseline_outcome) != ("unscored", "unscored")
    ]
    regressed = sum(p.outcome == "failed" != p.baseline_outcome for p in checked)
    fixed = sum(p.baseline_outcome == "failed" != p.outcome for p in checked)
    new_errors = sum(p.outcome == "error" != p.baseline_outcome for p in pairs)
    recovered = sum(p.baseline_outcome == "error" != p.outcome for p in pairs)
    blocked = _blocked_metrics(run.environment or {}, baseline.environment or {})
    return {
        "verdict": _verdict(regressed, fixed, len(checked), new_errors, recovered),
        "p_value": sign_test_p_value(regressed, fixed) if checked else None,
        "paired_examples": len(pairs),
        "checked_examples": len(checked),
        "regressed": regressed,
        "fixed": fixed,
        "identical_responses": sum(pair.identical for pair in pairs),
        "errors": sum(pair.outcome == "error" for pair in pairs),
        "baseline_errors": sum(pair.baseline_outcome == "error" for pair in pairs),
        "warnings": comparability_warnings(run, baseline),
        "metrics": [
            _compare_metric(name, kind, pairs, blocked.get(name)) for name, kind in COMPARED_METRICS
        ],
    }
