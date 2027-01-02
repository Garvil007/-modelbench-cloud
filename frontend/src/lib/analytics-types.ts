export type GroupBy = "model" | "engine" | "quantization" | "hardware" | "workload";

export interface QualityScore {
  source_key: string;
  source_label: string;
  score: number;
  examples: number;
}

/** One completed run. A metric that was not measured is null, never zero. */
export interface AnalyticsRun {
  id: string;
  created_at: string;
  source: "benchmark" | "load_test" | "quantization";
  is_demo: boolean;
  model_id: string;
  model: string;
  engine_id: string;
  engine: string;
  engine_type: string;
  quantization: string | null;
  hardware: string;
  workload: string;
  input_tokens: number;
  max_output_tokens: number;
  concurrency: number;
  /** "Standard", or the speculative decoding that the run used. */
  decoding?: string;
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  error_rate: number | null;
  throughput_tokens_per_sec: number | null;
  requests_per_sec: number | null;
  latency_avg_ms: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  ttft_avg_ms: number | null;
  ttft_p50_ms: number | null;
  ttft_p95_ms: number | null;
  time_per_output_token_ms: number | null;
  queue_wait_avg_ms: number | null;
  queue_wait_p95_ms: number | null;
  gpu_memory_mb: number | null;
  gpu_memory_source: "device_samples" | "process_peak" | "process_allocated" | null;
  gpu_memory_percent: number | null;
  gpu_utilization_percent: number | null;
  process_memory_mb: number | null;
  quality: QualityScore[];
}

export interface AnalyticsRunList {
  runs: AnalyticsRun[];
  total: number;
}

export interface MetricStat {
  median: number;
  min: number;
  max: number;
  runs: number;
}

export interface ComparisonGroup {
  key: string;
  run_count: number;
  metrics: Record<string, MetricStat | null>;
}

export interface Insight {
  rule: string;
  severity: "critical" | "warning" | "info";
  title: string;
  subject: string;
  explanation: string;
  evidence: { label: string; value: string; threshold: string | null }[];
  recommendations: string[];
  caveat: string | null;
  run_ids: string[];
}

export interface InsightCheck {
  rule: string;
  label: string;
  status: "triggered" | "clear" | "not_measured";
  detail: string;
}

export interface ComparisonResult {
  group_by: GroupBy;
  groups: ComparisonGroup[];
  warnings: string[];
  insights: Insight[];
  checks: InsightCheck[];
}
