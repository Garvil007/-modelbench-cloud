import {
  formatMetric,
  METRIC_LABELS,
  type EvaluationExample,
} from "@/lib/evaluation-types";
import type { EvaluationResponse, Outcome } from "@/lib/evaluation-types";
import { TextBlock } from "@/components/evaluation/shared";
import { StatusBadge } from "@/components/data-display/status-badge";

const OUTCOMES: Record<
  Outcome,
  { status: "success" | "error" | "neutral" | "warning"; label: string }
> = {
  passed: { status: "success", label: "Passed checks" },
  failed: { status: "error", label: "Failed checks" },
  unscored: { status: "neutral", label: "No check applies" },
  error: { status: "warning", label: "Generation error" },
};

const REASONS: Record<string, string> = {
  empty_response: "The response is empty.",
  exact_match_failed: "It does not match the expected output.",
  invalid_structure: "The structure is invalid.",
};

const SCORES = ["rouge_l", "semantic_similarity", "consistency"] as const;

export function ExamplePrompt({ example }: { example: EvaluationExample }) {
  return (
    <div className="flex flex-col gap-3">
      <TextBlock label={`Prompt ${example.position + 1}`} text={example.prompt} />
      {example.expected_output != null && (
        <TextBlock label="Expected output" text={example.expected_output} />
      )}
      {example.reference_answer != null && (
        <TextBlock label="Reference answer" text={example.reference_answer} />
      )}
    </div>
  );
}

export function ResponseView({
  title,
  response,
}: {
  title: string;
  response: EvaluationResponse;
}) {
  const outcome = OUTCOMES[response.outcome];
  const { metrics, judge } = response;
  const details = [
    ...SCORES.filter((name) => metrics[name] != null).map(
      (name) => `${METRIC_LABELS[name]} ${formatMetric(name, metrics[name])}`
    ),
    metrics.output_words != null && `${metrics.output_words} words`,
    response.latency_ms != null && `${Math.round(response.latency_ms)} ms`,
    judge?.score != null && `Judge ${judge.score}/5 (unvalidated)`,
  ].filter(Boolean);

  return (
    <div className="flex min-w-0 flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-medium">{title}</span>
        <StatusBadge status={outcome.status}>{outcome.label}</StatusBadge>
        {response.finish_reason === "length" && (
          <StatusBadge status="warning">Cut off at token limit</StatusBadge>
        )}
      </div>
      <TextBlock
        label={response.error ? "Error" : "Response"}
        text={response.error ?? (response.response_text || "(empty)")}
      />
      {response.failure_reasons
        .filter((reason) => reason in REASONS)
        .map((reason) => (
          <p key={reason} className="text-sm text-destructive">
            {REASONS[reason]}
            {reason === "invalid_structure" && ` ${metrics.structure_error ?? ""}`}
          </p>
        ))}
      <p className="text-xs text-muted-foreground">{details.join(" · ")}</p>
      {judge?.rationale && (
        <p className="text-xs text-muted-foreground">
          Judge&apos;s reason: {judge.rationale}
        </p>
      )}
      {judge?.error && (
        <p className="text-xs text-muted-foreground">Judge: {judge.error}</p>
      )}
    </div>
  );
}
