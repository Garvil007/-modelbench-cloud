import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  formatDelta,
  formatMetric,
  type EvaluationComparison,
  type EvaluationRun,
  type MetricComparison,
} from "@/lib/evaluation-types";
import { RegressionSummary } from "./comparison-panel";

function metric(overrides: Partial<MetricComparison>): MetricComparison {
  return {
    metric: "judge_score",
    kind: "unvalidated_judge",
    pairs: 30,
    value: 4.5,
    baseline: 3,
    delta: 1.5,
    change: "higher",
    ci_low: 1.2,
    ci_high: 1.8,
    note: null,
    ...overrides,
  };
}

function comparison(overrides: Partial<EvaluationComparison>): EvaluationComparison {
  const run = {} as EvaluationRun;
  return {
    run,
    baseline: run,
    verdict: "no_clear_change",
    p_value: 0.25,
    paired_examples: 12,
    checked_examples: 8,
    regressed: 3,
    fixed: 0,
    identical_responses: 4,
    errors: 0,
    baseline_errors: 0,
    warnings: [],
    metrics: [],
    ...overrides,
  };
}

describe("RegressionSummary", () => {
  it("never turns a higher judge score into a quality claim", () => {
    render(
      <RegressionSummary
        comparison={comparison({
          verdict: "no_deterministic_checks",
          p_value: null,
          metrics: [metric({})],
        })}
      />
    );
    const row = screen.getByRole("row", { name: /Judge score/ });

    expect(within(row).getByText("Unvalidated opinion")).toBeInTheDocument();
    expect(within(row).getByText("Higher")).toBeInTheDocument();
    expect(screen.getByText("Can't tell")).toBeInTheDocument();
    expect(screen.queryByText(/better|improve/i)).not.toBeInTheDocument();
  });

  it("shows flips even when the verdict is inconclusive", () => {
    render(<RegressionSummary comparison={comparison({})} />);

    expect(screen.getByText("No clear change")).toBeInTheDocument();
    expect(screen.getByText(/3 went from pass to fail/)).toBeInTheDocument();
    expect(
      screen.getByText(/does not show that the two runs are equivalent/)
    ).toBeVisible();
  });

  it("lists confounders, errors and why a metric was not compared", () => {
    render(
      <RegressionSummary
        comparison={comparison({
          errors: 2,
          warnings: ["Different seed: 1 vs 2 (baseline)."],
          metrics: [
            metric({
              value: null,
              baseline: null,
              delta: null,
              change: "not_comparable",
              note: "Runs used different judges",
            }),
          ],
        })}
      />
    );

    expect(screen.getByText("Different seed: 1 vs 2 (baseline).")).toBeInTheDocument();
    expect(screen.getByText(/generation failed: 2 in this run/)).toBeInTheDocument();
    expect(screen.getByText("Runs used different judges")).toBeInTheDocument();
  });
});

describe("metric formatting", () => {
  it("renders missing values as a dash, not zero", () => {
    expect(formatMetric("rouge_l", null)).toBe("—");
    expect(formatMetric("exact_match", undefined)).toBe("—");
    expect(formatMetric("rouge_l", 0)).toBe("0.00");
  });

  it("formats rates as percentages and their differences as points", () => {
    expect(formatMetric("exact_match", 0.5)).toBe("50.0%");
    expect(formatDelta("exact_match", -0.125)).toBe("-12.5 pts");
    expect(formatDelta("latency_ms", 40.4)).toBe("+40");
  });
});
