import type { BenchmarkJob, BenchmarkJobCreate } from "@/lib/benchmark-types";
import type { EvaluationRun, EvaluationRunCreate } from "@/lib/evaluation-types";
import type { LoadTest, LoadTestCreate } from "@/lib/load-test-types";
import type {
  QuantizationComparison,
  QuantizationComparisonCreate,
  QuantizationMethod,
} from "@/lib/quantization-types";

/**
 * The settings of an earlier run, to start the same one again. A repeat is a new
 * run with its own results: it never continues or replaces the old one.
 */
export function repeatBenchmark(job: BenchmarkJob): BenchmarkJobCreate {
  const saved = job.speculative_decoding;
  return {
    model_id: job.model_id,
    inference_engine_id: job.inference_engine_id,
    gpu_device_id: job.gpu_device_id,
    hardware_configuration: job.hardware_configuration,
    concurrency: job.concurrency,
    input_tokens: job.input_tokens,
    output_tokens: job.output_tokens,
    num_requests: job.num_requests,
    max_output_tokens: job.max_output_tokens,
    temperature: job.temperature,
    prompt_dataset: job.prompt_dataset,
    // Without the saved compatibility: the server may have changed since.
    ...(saved && {
      speculative_decoding: {
        enabled: saved.enabled,
        method: saved.method,
        target_model: saved.target_model,
        target_revision: saved.target_revision,
        draft_model: saved.draft_model,
        draft_revision: saved.draft_revision,
        num_speculative_tokens: saved.num_speculative_tokens,
        engine_options: saved.engine_options,
        hardware_requirements: saved.hardware_requirements,
      },
    }),
  };
}

export function repeatLoadTest(run: LoadTest): LoadTestCreate {
  return {
    model_id: run.model_id,
    inference_engine_id: run.inference_engine_id,
    name: run.name,
    concurrency_levels: run.concurrency_levels,
    input_tokens: run.input_tokens,
    output_tokens: run.output_tokens,
    num_requests: run.num_requests,
    max_output_tokens: run.max_output_tokens,
    temperature: run.temperature,
    prompt_dataset: run.prompt_dataset,
  };
}

export function repeatComparison(
  run: QuantizationComparison
): QuantizationComparisonCreate {
  return {
    model_id: run.model_id,
    inference_engine_id: run.inference_engine_id,
    name: run.name,
    quantization_methods: run.quantization_methods as QuantizationMethod[],
    baseline_quantization: run.baseline_quantization as QuantizationMethod,
    input_tokens: run.input_tokens,
    output_tokens: run.output_tokens,
    num_requests: run.num_requests,
    max_output_tokens: run.max_output_tokens,
    temperature: run.temperature,
    prompt_dataset: run.prompt_dataset,
    run_quality_eval: run.run_quality_eval,
  };
}

export function repeatEvaluation(run: EvaluationRun): EvaluationRunCreate {
  return {
    model_id: run.model_id,
    inference_engine_id: run.inference_engine_id,
    dataset_id: run.dataset_id,
    baseline_run_id: run.baseline_run_id,
    judge_engine_id: run.judge_engine_id,
    name: run.name,
    quantization: run.quantization,
    temperature: run.temperature,
    max_output_tokens: run.max_output_tokens,
    seed: run.seed,
    consistency_samples: run.consistency_samples,
    semantic_enabled: run.semantic_enabled,
  };
}

/** Whether a run ended without results, so repeating it makes sense. */
export function canRepeat(run: { status: string }): boolean {
  return run.status === "failed" || run.status === "cancelled";
}
