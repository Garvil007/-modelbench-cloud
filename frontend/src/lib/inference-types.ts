export type EngineType = "transformers" | "vllm" | "sglang" | "llamacpp";

export interface InferenceEngine {
  id: string;
  name: string;
  version: string | null;
  description: string | null;
  engine_type: EngineType;
  model_path: string | null;
  dtype: string;
  device: string;
  timeout_seconds: number;
  max_retries: number;
  is_active: boolean;
  /** The server behind this engine runs no real model. */
  is_demo: boolean;
  /** Set while the engine cannot run, e.g. without a connected GPU worker. */
  unavailable_reason: string | null;
  created_at: string;
}

export interface EngineCreate {
  name: string;
  engine_type: EngineType;
  model_path: string | null;
  endpoint_url: string | null;
  api_key: string | null;
  device: string;
  is_demo: boolean;
}

export interface EngineHealth {
  engine_id: string;
  healthy: boolean;
  detail: string | null;
}

export interface GenerateRequest {
  model_id: string;
  engine_id: string;
  prompt: string;
  temperature: number;
  max_tokens: number;
}

export interface GenerateResult {
  text: string;
  tokens_generated: number | null;
  finish_reason: string | null;
  generation_time_ms: number;
  wall_time_ms: number;
  engine_type: EngineType;
  model_name: string;
}
