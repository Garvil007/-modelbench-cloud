import type {
  BenchmarkJob,
  BenchmarkJobStatus,
  BenchmarkResult,
} from "@/lib/benchmark-types";

export type QuantizationMethod =
  "fp32" | "fp16" | "bf16" | "int8" | "int4" | "awq" | "gptq";

export const QUANTIZATION_METHOD_LABELS: Record<QuantizationMethod, string> = {
  fp32: "FP32",
  fp16: "FP16",
  bf16: "BF16",
  int8: "INT8",
  int4: "INT4",
  awq: "AWQ",
  gptq: "GPTQ",
};

export function methodLabel(method: string): string {
  return QUANTIZATION_METHOD_LABELS[method as QuantizationMethod] ?? method.toUpperCase();
}

export interface QuantizationComparisonCreate {
  model_id: string;
  inference_engine_id: string;
  name?: string | null;
  quantization_methods: QuantizationMethod[];
  baseline_quantization?: QuantizationMethod | null;
  input_tokens: number;
  output_tokens: number;
  num_requests?: number;
  max_output_tokens?: number | null;
  temperature?: number;
  prompt_dataset?: string;
  run_quality_eval?: boolean;
}

export interface QuantizationComparison {
  id: string;
  model_id: string;
  inference_engine_id: string;
  name: string | null;
  quantization_methods: string[];
  baseline_quantization: string;
  input_tokens: number;
  output_tokens: number;
  num_requests: number;
  max_output_tokens: number;
  temperature: number;
  prompt_dataset: string;
  run_quality_eval: boolean;
  current_quantization: string | null;
  status: BenchmarkJobStatus;
  /** Above 1 if another worker continued the run after its worker had stopped. */
  attempt: number;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface QuantizationResult {
  quantization_method: string;
  supported: boolean;
  skip_reason: string | null;
  model_load_time_seconds: number | null;
  gpu_memory_mb: number | null;
  peak_gpu_memory_mb: number | null;
  model_size_disk_gb: number | null;
  quality_score: number | null;
  quality_details: Record<string, unknown> | null;
  hardware_metadata: Record<string, unknown> | null;
  created_at: string;
}

export interface QuantizationMethodResult {
  quantization: string;
  job: BenchmarkJob;
  benchmark_result: BenchmarkResult | null;
  quantization_result: QuantizationResult | null;
}

export interface QuantizationComparisonRow {
  quantization: string;
  supported: boolean;
  skip_reason: string | null;
  model_load_time_seconds: number | null;
  gpu_memory_mb: number | null;
  peak_gpu_memory_mb: number | null;
  model_size_disk_gb: number | null;
  quality_score: number | null;
  throughput_tokens_per_sec: number | null;
  latency_p95_ms: number | null;
  ttft_avg_ms: number | null;
  is_baseline: boolean;
  pct_vs_baseline: Record<string, number | null>;
}

export interface QuantizationComparisonDetail {
  comparison: QuantizationComparison;
  methods: QuantizationMethodResult[];
  comparison_table: QuantizationComparisonRow[];
}

export interface SupportedQuantization {
  engine_type: string;
  supported_methods: string[];
  notes: string;
}
