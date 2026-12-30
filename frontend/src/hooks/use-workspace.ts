import { useApi } from "@/hooks/use-api";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";

export interface Workspace {
  models: RegisteredModel[];
  /** The engines a new run can use. */
  engines: InferenceEngine[];
  /** Also the disabled ones, which old runs still refer to. */
  allEngines: InferenceEngine[];
}

/** The registered models and the engines, which every run is made of. */
export function useWorkspace(): { workspace: Workspace | null; error: string | null } {
  const models = useApi<RegisteredModel[]>("/api/v1/models?limit=200");
  const engines = useApi<InferenceEngine[]>("/api/v1/engines?include_disabled=true");
  return {
    workspace:
      models.data && engines.data
        ? {
            models: models.data,
            engines: engines.data.filter((engine) => engine.is_active),
            allEngines: engines.data,
          }
        : null,
    error: models.error ?? engines.error,
  };
}

/** Names for a run's model and engine. */
export function runNames(
  workspace: Workspace | null,
  run: { model_id: string; inference_engine_id: string }
): { model: string; engine: string; isDemoEngine: boolean } {
  const model = workspace?.models.find((item) => item.id === run.model_id);
  const engine = workspace?.allEngines.find(
    (item) => item.id === run.inference_engine_id
  );
  return {
    model: model?.name ?? "Unknown model",
    engine: engine?.name ?? "Unknown engine",
    isDemoEngine: engine?.is_demo ?? false,
  };
}
