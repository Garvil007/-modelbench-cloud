from __future__ import annotations

from collections import Counter

import numpy as np

AVERAGED_METRICS = (
    "exact_match",
    "structured_valid",
    "rouge_l",
    "semantic_similarity",
    "consistency",
    "output_chars",
    "output_words",
)


def _mean(values: list[float]) -> dict:
    """`n` travels with every mean so partial coverage stays visible."""
    return {"mean": sum(values) / len(values) if values else None, "n": len(values)}


def summarize(rows: list[dict]) -> dict:
    """Aggregates scored rows (outcome, metrics, latency_ms,
    tokens_generated, finish_reason, judge) into one run summary."""
    latencies = [row["latency_ms"] for row in rows if row["latency_ms"] is not None]
    tokens = [row["tokens_generated"] for row in rows if row["tokens_generated"] is not None]
    judge_scores = [
        row["judge"]["score"] for row in rows if row["judge"] and row["judge"]["score"] is not None
    ]
    outcomes = Counter(row["outcome"] for row in rows)
    return {
        "total": len(rows),
        "outcomes": {key: outcomes[key] for key in ("passed", "failed", "unscored", "error")},
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
        "metrics": {
            name: _mean(
                [
                    float(row["metrics"][name])
                    for row in rows
                    if row["metrics"].get(name) is not None
                ]
            )
            for name in AVERAGED_METRICS
        }
        | {"output_tokens": _mean(tokens), "judge_score": _mean(judge_scores)},
        "latency_ms": {
            "mean": float(np.mean(latencies)) if latencies else None,
            "p50": float(np.percentile(latencies, 50)) if latencies else None,
            "p95": float(np.percentile(latencies, 95)) if latencies else None,
            "n": len(latencies),
        },
    }
