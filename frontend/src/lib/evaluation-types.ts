import type { BenchmarkJobStatus } from "@/lib/benchmark-types";

export type Outcome = "passed" | "failed" | "unscored" | "error";
export type ChangeFilter = "all" | "changed" | "regressed" | "fixed" | "errored";

export interface Page<T> {
  items: T[];
  total: number;
}

export interface EvaluationDataset {
  id: string;
  name: string;
  description: string | null;
  content_sha256: string;
  example_count: number;
  expected_output_count: number;
  reference_answer_count: number;
  structured_count: number;
  created_at: string;
}

export interface EvaluationExample {
  id: string;
  position: number;
  prompt: string;
  expected_output: string | null;
  reference_answer: string | null;
  metadata: Record<string, unknown> | null;
}

export interface EvaluationRunCreate {
  model_id: string;
  inference_engine_id: string;
  dataset_id: string;
  baseline_run_id: string | null;
  judge_engine_id: string | null;
  name: string | null;
  quantization: string | null;
  temperature: number;
  max_output_tokens: number;
  seed: number;
  consistency_samples: number;
  semantic_enabled: boolean;
}

export interface MeanMetric {
  mean: number | null;
  n: number;
}

export interface EvaluationSummary {
  total: number;
  outcomes: Record<Outcome, number>;
  truncated: number;
  metrics: Record<string, MeanMetric>;
  latency_ms: { mean: number | null; p50: number | null; p95: number | null; n: number };
}

interface ScorerStatus {
  status: "ok" | "disabled" | "not_applicable" | "unavailable" | "failed";
  reason?: string;
}

export interface EvaluationEnvironment {
  engine_name: string;
  engine_type: string;
  served_model: string;
  device: string | null;
  dtype: string | null;
  prompt_format: "chat_template" | "raw_text";
  seed_applied: boolean;
  quantization_applied: boolean;
  scorer_version: string;
  embedding: ScorerStatus & { model?: string; backend?: string };
  judge: ScorerStatus & {
    engine_name?: string;
    served_model?: string;
    prompt_version?: string;
  };
}

export interface EvaluationRun extends EvaluationRunCreate {
  id: string;
  top_p: number;
  status: BenchmarkJobStatus;
  current_phase: "generating" | "scoring" | "judging" | null;
  total_examples: number;
  completed_examples: number;
  /** Above 1 if another worker continued the run after its worker had stopped. */
  attempt: number;
  error_message: string | null;
  environment: EvaluationEnvironment | null;
  summary: EvaluationSummary | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface ResponseMetrics {
  exact_match?: boolean | null;
  structured_valid?: boolean | null;
  structure_error?: string | null;
  rouge_l?: number | null;
  semantic_similarity?: number | null;
  consistency?: number | null;
  output_chars?: number;
  output_words?: number;
}

export interface EvaluationResponse {
  position: number;
  response_text: string | null;
  extra_samples: string[];
  latency_ms: number | null;
  tokens_generated: number | null;
  finish_reason: string | null;
  error: string | null;
  outcome: Outcome;
  failure_reasons: string[];
  metrics: ResponseMetrics;
  judge: { score: number | null; rationale: string | null; error: string | null } | null;
}

export interface EvaluatedExample {
  example: EvaluationExample;
  response: EvaluationResponse;
}

export interface ComparedExample extends EvaluatedExample {
  baseline: EvaluationResponse;
}

export interface MetricComparison {
  metric: string;
  kind:
    | "deterministic"
    | "similarity_proxy"
    | "unvalidated_judge"
    | "behavior"
    | "performance";
  pairs: number;
  value: number | null;
  baseline: number | null;
  delta: number | null;
  change:
    | "higher"
    | "lower"
    | "no_clear_change"
    | "insufficient_data"
    | "no_data"
    | "not_comparable";
  ci_low: number | null;
  ci_high: number | null;
  note: string | null;
}

export interface EvaluationComparison {
  run: EvaluationRun;
  baseline: EvaluationRun;
  verdict:
    | "regression"
    | "more_errors"
    | "fewer_failures"
    | "no_clear_change"
    | "no_deterministic_checks";
  p_value: number | null;
  paired_examples: number;
  checked_examples: number;
  regressed: number;
  fixed: number;
  identical_responses: number;
  errors: number;
  baseline_errors: number;
  warnings: string[];
  metrics: MetricComparison[];
}

export const METRIC_LABELS: Record<string, string> = {
  exact_match: "Exact match",
  structured_valid: "Valid structure",
  rouge_l: "ROUGE-L F1",
  semantic_similarity: "Semantic similarity",
  judge_score: "Judge score (1–5)",
  consistency: "Consistency",
  output_words: "Output length (words)",
  latency_ms: "Latency (ms)",
};

const PERCENT_METRICS = new Set(["exact_match", "structured_valid"]);
const WHOLE_NUMBER_METRICS = new Set(["output_words", "latency_ms"]);

/** Missing values render as a dash, never as zero. */
export function formatMetric(name: string, value: number | null | undefined): string {
  if (value == null) return "—";
  if (PERCENT_METRICS.has(name)) return `${(value * 100).toFixed(1)}%`;
  return value.toFixed(WHOLE_NUMBER_METRICS.has(name) ? 0 : 2);
}

export function formatDelta(name: string, delta: number | null): string {
  if (delta == null) return "—";
  const sign = delta > 0 ? "+" : "";
  if (PERCENT_METRICS.has(name)) return `${sign}${(delta * 100).toFixed(1)} pts`;
  return `${sign}${formatMetric(name, delta)}`;
}

export function runLabel(run: EvaluationRun): string {
  if (run.name) return run.name;
  const engine = run.environment?.engine_name ?? "Run";
  const precision = run.quantization ? ` · ${run.quantization.toUpperCase()}` : "";
  return `${engine}${precision} · ${run.id.slice(0, 8)}`;
}
