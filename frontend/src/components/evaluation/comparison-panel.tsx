"use client";

import { useState } from "react";
import {
  formatDelta,
  formatMetric,
  METRIC_LABELS,
  runLabel,
  type ChangeFilter,
  type ComparedExample,
  type EvaluationComparison,
  type EvaluationRun,
  type MetricComparison,
  type Page,
} from "@/lib/evaluation-types";
import { useApi } from "@/hooks/use-api";
import { ErrorNote, Field, Pager, Select } from "@/components/evaluation/shared";
import { ExamplePrompt, ResponseView } from "@/components/evaluation/response-view";
import { StatusBadge } from "@/components/data-display/status-badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const PAGE_SIZE = 5;

const VERDICTS: Record<
  EvaluationComparison["verdict"],
  { status: "error" | "success" | "neutral"; label: string; detail: string }
> = {
  regression: {
    status: "error",
    label: "Regression on checks",
    detail: "More examples went from pass to fail than chance would explain.",
  },
  more_errors: {
    status: "error",
    label: "More generation errors",
    detail:
      "Many more examples returned no answer than in the baseline. The checks below only cover the ones that did.",
  },
  fewer_failures: {
    status: "success",
    label: "Fewer failed checks",
    detail:
      "More examples went from fail to pass than chance would explain, on this dataset.",
  },
  no_clear_change: {
    status: "neutral",
    label: "No clear change",
    detail:
      "The flips could be chance. This does not show that the two runs are equivalent.",
  },
  no_deterministic_checks: {
    status: "neutral",
    label: "Can't tell",
    detail:
      "No example could be checked in both runs. Similarity scores alone can't show a regression.",
  },
};

const KINDS: Record<MetricComparison["kind"], string> = {
  deterministic: "Check",
  similarity_proxy: "Similarity, not correctness",
  unvalidated_judge: "Unvalidated opinion",
  behavior: "Behavior",
  performance: "Performance",
};

const CHANGES: Record<MetricComparison["change"], string> = {
  higher: "Higher",
  lower: "Lower",
  no_clear_change: "No clear change",
  insufficient_data: "Too few examples",
  no_data: "Not measured in both",
  not_comparable: "Not comparable",
};

const FILTERS: Record<ChangeFilter, string> = {
  changed: "Text changed",
  regressed: "Pass to fail",
  fixed: "Fail to pass",
  errored: "New generation errors",
  all: "All examples",
};

function interval(row: MetricComparison): string {
  if (row.ci_low == null || row.ci_high == null) return "—";
  return `${formatDelta(row.metric, row.ci_low)} to ${formatDelta(row.metric, row.ci_high)}`;
}

export function RegressionSummary({ comparison }: { comparison: EvaluationComparison }) {
  const verdict = VERDICTS[comparison.verdict];
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-1">
        <div>
          <StatusBadge status={verdict.status}>{verdict.label}</StatusBadge>
        </div>
        <p className="text-sm">{verdict.detail}</p>
        <p className="text-sm text-muted-foreground">
          {comparison.regressed} went from pass to fail and {comparison.fixed} from fail
          to pass, out of {comparison.checked_examples} checked in both runs
          {comparison.p_value != null &&
            ` (sign test p = ${comparison.p_value.toFixed(3)})`}
          . {comparison.identical_responses} of {comparison.paired_examples} responses are
          identical.
        </p>
        {comparison.errors + comparison.baseline_errors > 0 && (
          <p className="text-sm text-muted-foreground">
            Left out because generation failed: {comparison.errors} in this run,{" "}
            {comparison.baseline_errors} in the baseline.
          </p>
        )}
      </div>

      {comparison.warnings.length > 0 && (
        <div className="rounded-lg bg-amber-50 p-3 text-sm text-amber-800 dark:bg-amber-500/10 dark:text-amber-300">
          <p className="font-medium">Other things differ between these runs</p>
          <ul className="list-disc pl-5">
            {comparison.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b text-left text-xs text-muted-foreground">
              {[
                "Metric",
                "Kind",
                "This run",
                "Baseline",
                "Difference",
                "95% interval",
                "Reading",
                "Pairs",
              ].map((heading) => (
                <th key={heading} scope="col" className="py-1.5 pr-3 font-medium">
                  {heading}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {comparison.metrics.map((row) => (
              <tr key={row.metric} className="border-b last:border-0">
                <th scope="row" className="py-1.5 pr-3 text-left font-medium">
                  {METRIC_LABELS[row.metric] ?? row.metric}
                </th>
                <td className="py-1.5 pr-3 text-muted-foreground">{KINDS[row.kind]}</td>
                <td className="py-1.5 pr-3">{formatMetric(row.metric, row.value)}</td>
                <td className="py-1.5 pr-3">{formatMetric(row.metric, row.baseline)}</td>
                <td className="py-1.5 pr-3">{formatDelta(row.metric, row.delta)}</td>
                <td className="py-1.5 pr-3 whitespace-nowrap">{interval(row)}</td>
                <td className="py-1.5 pr-3">{row.note ?? CHANGES[row.change]}</td>
                <td className="py-1.5 pr-3">{row.pairs}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SideBySide({ runId, baselineId }: { runId: string; baselineId: string }) {
  const [filter, setFilter] = useState<ChangeFilter>("changed");
  const [page, setPage] = useState(0);
  const { data, error } = useApi<Page<ComparedExample>>(
    `/api/v1/evaluations/${runId}/comparison/examples?baseline_run_id=${baselineId}&change=${filter}&skip=${page * PAGE_SIZE}&limit=${PAGE_SIZE}`
  );
  return (
    <Card>
      <CardHeader>
        <CardTitle>Side-by-side responses{data ? ` (${data.total})` : ""}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="max-w-xs">
          <Field label="Show" htmlFor="change-filter">
            <Select
              id="change-filter"
              value={filter}
              onChange={(e) => {
                setFilter(e.target.value as ChangeFilter);
                setPage(0);
              }}
            >
              {Object.entries(FILTERS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </Select>
          </Field>
        </div>
        {error && <ErrorNote>{error}</ErrorNote>}
        {data?.total === 0 && (
          <p className="text-sm text-muted-foreground">No examples match this filter.</p>
        )}
        {data?.items.map(({ example, response, baseline }) => (
          <div key={example.id} className="flex flex-col gap-3 border-t pt-4">
            <ExamplePrompt example={example} />
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <ResponseView title="Baseline" response={baseline} />
              <ResponseView title="This run" response={response} />
            </div>
          </div>
        ))}
        <Pager
          page={page}
          pageSize={PAGE_SIZE}
          total={data?.total ?? 0}
          onChange={setPage}
        />
      </CardContent>
    </Card>
  );
}

interface ComparisonPanelProps {
  run: EvaluationRun;
  /** Completed runs on the same dataset, excluding `run`. */
  baselines: EvaluationRun[];
}

export function ComparisonPanel({ run, baselines }: ComparisonPanelProps) {
  const [baselineId, setBaselineId] = useState(run.baseline_run_id ?? "");
  const { data, error } = useApi<EvaluationComparison>(
    baselineId
      ? `/api/v1/evaluations/${run.id}/comparison?baseline_run_id=${baselineId}`
      : null
  );
  return (
    <>
      <Card>
        <CardHeader>
          <CardTitle>Regression summary</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {baselines.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              Run this dataset again with another engine or quantization to compare the
              two.
            </p>
          ) : (
            <div className="max-w-md">
              <Field label="Baseline" htmlFor="comparison-baseline">
                <Select
                  id="comparison-baseline"
                  value={baselineId}
                  onChange={(e) => setBaselineId(e.target.value)}
                >
                  <option value="">Choose a baseline</option>
                  {baselines.map((baseline) => (
                    <option key={baseline.id} value={baseline.id}>
                      {runLabel(baseline)}
                    </option>
                  ))}
                </Select>
              </Field>
            </div>
          )}
          {error && <ErrorNote>{error}</ErrorNote>}
          {data && <RegressionSummary comparison={data} />}
        </CardContent>
      </Card>
      {data && <SideBySide key={baselineId} runId={run.id} baselineId={baselineId} />}
    </>
  );
}
