"use client";

import { useState } from "react";
import {
  formatMetric,
  METRIC_LABELS,
  type EvaluatedExample,
  type EvaluationRun,
  type EvaluationSummary,
  type Page,
} from "@/lib/evaluation-types";
import { useApi } from "@/hooks/use-api";
import { ErrorNote, Pager } from "@/components/evaluation/shared";
import { ExamplePrompt, ResponseView } from "@/components/evaluation/response-view";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const PAGE_SIZE = 5;

const METRIC_NOTES: Record<string, string> = {
  exact_match: "Matches the expected output",
  structured_valid: "Parses and fits the schema",
  rouge_l: "Word overlap with the reference",
  semantic_similarity: "Closeness in topic, not correctness",
  consistency: "Agreement between repeated samples",
  output_words: "Average per response",
  judge_score: "Another model's opinion, unvalidated",
};

function MetricTile({
  label,
  value,
  coverage,
  note,
}: {
  label: string;
  value: string;
  coverage: string;
  note: string;
}) {
  return (
    <div className="flex flex-col gap-1 rounded-lg border p-4">
      <span className="text-sm text-muted-foreground">{label}</span>
      <span className="text-2xl font-semibold tracking-tight">{value}</span>
      <span className="text-xs text-muted-foreground">{coverage}</span>
      <span className="text-xs text-muted-foreground">{note}</span>
    </div>
  );
}

export function QualityMetrics({ summary }: { summary: EvaluationSummary }) {
  const { outcomes, latency_ms: latency } = summary;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Quality metrics</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <p className="text-sm">
          {outcomes.passed} passed, {outcomes.failed} failed, {outcomes.unscored} had no
          check that applies, {outcomes.error} could not be generated.
          {summary.truncated > 0 && ` ${summary.truncated} hit the output token limit.`}
        </p>
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {Object.entries(METRIC_NOTES).map(([name, note]) => {
            const metric = summary.metrics[name];
            return (
              <MetricTile
                key={name}
                label={METRIC_LABELS[name]}
                value={formatMetric(name, metric?.mean)}
                coverage={
                  metric?.n
                    ? `Measured on ${metric.n} of ${summary.total}`
                    : "Not measured"
                }
                note={note}
              />
            );
          })}
          <MetricTile
            label="Latency, median"
            value={latency.p50 == null ? "—" : `${latency.p50.toFixed(0)} ms`}
            coverage={`Measured on ${latency.n} of ${summary.total}`}
            note={
              latency.p95 == null ? "" : `95th percentile ${latency.p95.toFixed(0)} ms`
            }
          />
        </div>
      </CardContent>
    </Card>
  );
}

function scorerText(scorer: { status: string; reason?: string }, whenOk: string): string {
  if (scorer.status === "ok") return whenOk;
  if (scorer.status === "disabled") return "Off";
  if (scorer.status === "not_applicable") return "No reference answers in this dataset";
  return `Not measured: ${scorer.reason ?? "unknown reason"}`;
}

export function RunConfiguration({ run }: { run: EvaluationRun }) {
  const env = run.environment;
  const rows: [string, string][] = [
    ["Temperature", String(run.temperature)],
    ["Top-p", String(run.top_p)],
    ["Max output tokens", String(run.max_output_tokens)],
    ["Samples per prompt", String(run.consistency_samples)],
    [
      "Seed",
      env && !env.seed_applied
        ? `${run.seed} (ignored by this engine)`
        : String(run.seed),
    ],
  ];
  if (env) {
    const quantization = run.quantization?.toUpperCase();
    rows.push(
      ["Engine", `${env.engine_name} (${env.engine_type})`],
      ["Model reported by engine", env.served_model],
      [
        "Quantization",
        quantization
          ? `${quantization}${env.quantization_applied ? "" : " (label, not verified)"}`
          : "Engine default",
      ],
      [
        "Prompt format",
        env.prompt_format === "chat_template" ? "Chat template" : "Raw text",
      ],
      ["Embedding model", scorerText(env.embedding, env.embedding.model ?? "")],
      [
        "Judge",
        scorerText(
          env.judge,
          `${env.judge.served_model} (prompt v${env.judge.prompt_version})`
        ),
      ],
      ["Scorer version", env.scorer_version]
    );
  }
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm md:grid-cols-4">
      {rows.map(([label, value]) => (
        <div key={label} className="min-w-0">
          <dt className="text-xs text-muted-foreground">{label}</dt>
          <dd className="break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function FailedExamples({ runId }: { runId: string }) {
  const [page, setPage] = useState(0);
  const { data, error } = useApi<Page<EvaluatedExample>>(
    `/api/v1/evaluations/${runId}/responses?outcome=failed&outcome=error&skip=${page * PAGE_SIZE}&limit=${PAGE_SIZE}`
  );
  return (
    <Card>
      <CardHeader>
        <CardTitle>Failed examples{data ? ` (${data.total})` : ""}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        {data?.total === 0 && (
          <p className="text-sm text-muted-foreground">
            No example failed a check. Examples without a check are not counted as
            correct.
          </p>
        )}
        {data?.items.map(({ example, response }) => (
          <div
            key={example.id}
            className="grid grid-cols-1 gap-4 border-t pt-4 first:border-0 first:pt-0 md:grid-cols-2"
          >
            <ExamplePrompt example={example} />
            <ResponseView title="Output" response={response} />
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
