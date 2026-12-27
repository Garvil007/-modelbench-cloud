import type { BenchmarkJob, BenchmarkJobStatus, BenchmarkResult } from "@/lib/benchmark-types";

export interface LoadTestCreate {
  model_id: string;
  inference_engine_id: string;
  name?: string | null;
  concurrency_levels: number[];
  input_tokens: number;
  output_tokens: number;
  num_requests?: number;
  max_output_tokens?: number | null;
  temperature?: number;
  prompt_dataset?: string;
}

export interface LoadTest {
  id: string;
  model_id: string;
  inference_engine_id: string;
  name: string | null;
  concurrency_levels: number[];
  input_tokens: number;
  output_tokens: number;
  num_requests: number;
  max_output_tokens: number;
  temperature: number;
  prompt_dataset: string;
  current_concurrency: number | null;
  status: BenchmarkJobStatus;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface ConcurrencyLevelResult {
  concurrency: number;
  job: BenchmarkJob;
  result: BenchmarkResult | null;
}

export interface LoadTestDetail {
  load_test: LoadTest;
  levels: ConcurrencyLevelResult[];
}

export const LOAD_TEST_TERMINAL_STATUSES: BenchmarkJobStatus[] = [
  "completed",
  "failed",
  "cancelled",
];
