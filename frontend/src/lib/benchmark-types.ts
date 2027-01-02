import type {
  SpeculativeDecoding,
  SpeculativeDecodingConfig,
} from "@/lib/speculative-types";

export interface GpuDevice {
  id: string;
  name: string;
  vendor: string;
  memory_gb: number | null;
  compute_capability: string | null;
  device_index: number | null;
  is_available: boolean;
  created_at: string;
}

export type BenchmarkJobStatus =
  | "pending"
  | "queued"
  | "initializing"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export interface BenchmarkJobCreate {
  model_id: string;
  inference_engine_id: string;
  gpu_device_id?: string | null;
  hardware_configuration?: string | null;
  concurrency: number;
  input_tokens: number;
  output_tokens: number;
  num_requests: number;
  max_output_tokens: number;
  temperature: number;
  prompt_dataset: string;
  /** Left out for a standard run. */
  speculative_decoding?: SpeculativeDecodingConfig;
}

export interface BenchmarkJob {
  id: string;
  model_id: string;
  inference_engine_id: string;
  /** Set for a job that is one step of a load test or a quantization comparison. */
  load_test_id: string | null;
  quantization_comparison_id: string | null;
  quantization: string | null;
  is_demo: boolean;
  gpu_device_id: string | null;
  hardware_configuration: string | null;
  concurrency: number;
  input_tokens: number;
  output_tokens: number;
  num_requests: number;
  max_output_tokens: number;
  temperature: number;
  prompt_dataset: string;
  completed_requests: number;
  status: BenchmarkJobStatus;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  /** Null for a standard run. */
  speculative_decoding?: SpeculativeDecoding | null;
}

export interface BenchmarkResult {
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  error_rate: number;
  total_tokens_generated: number;
  input_token_count: number;
  duration_seconds: number;
  throughput_tokens_per_sec: number;
  total_tokens_per_sec: number;
  requests_per_sec: number;
  latency_avg_ms: number;
  latency_p50_ms: number;
  latency_p90_ms: number;
  latency_p95_ms: number;
  latency_p99_ms: number;
  ttft_avg_ms: number;
  ttft_p50_ms: number;
  ttft_p90_ms: number;
  ttft_p95_ms: number;
  ttft_p99_ms: number;
  queue_wait_avg_ms: number;
  queue_wait_p95_ms: number;
  hardware_metadata: Record<string, unknown> | null;
}

export interface BenchmarkJobDetail {
  job: BenchmarkJob;
  result: BenchmarkResult | null;
  metrics: unknown[];
  evaluation_results: unknown[];
}

export const TERMINAL_STATUSES: BenchmarkJobStatus[] = [
  "completed",
  "failed",
  "cancelled",
];
