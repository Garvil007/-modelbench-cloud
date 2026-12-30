import { useId } from "react";
import { EngineOptions } from "@/components/data-display/engine-options";
import { Field, Select } from "@/components/evaluation/shared";
import type { Workspace } from "@/hooks/use-workspace";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";

/** An engine loads its own model. If that is not the selected one, say so. */
export function targetWarning(
  model: RegisteredModel | undefined,
  engine: InferenceEngine | undefined
): string | null {
  if (!engine?.model_path || !model?.hf_model_id) return null;
  if (engine.model_path === model.hf_model_id) return null;
  return `This engine runs ${engine.model_path}, not ${model.hf_model_id}. Results would be saved under the wrong model.`;
}

/** The model and engine selects every run form starts with. */
export function RunTarget({
  workspace,
  modelId,
  engineId,
  onModelChange,
  onEngineChange,
}: {
  workspace: Workspace;
  modelId: string;
  engineId: string;
  onModelChange: (id: string) => void;
  onEngineChange: (id: string) => void;
}) {
  const id = useId();
  const engine = workspace.engines.find((item) => item.id === engineId);
  const warning = targetWarning(
    workspace.models.find((item) => item.id === modelId),
    engine
  );
  return (
    <>
      <Field label="Model" htmlFor={`${id}-model`}>
        <Select
          id={`${id}-model`}
          value={modelId}
          onChange={(event) => onModelChange(event.target.value)}
        >
          {workspace.models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </Select>
      </Field>
      <Field
        label="Inference engine"
        htmlFor={`${id}-engine`}
        hint={
          engine?.is_demo
            ? "Demo engine: it runs no real model. Results are marked as demo data."
            : undefined
        }
      >
        <Select
          id={`${id}-engine`}
          value={engineId}
          onChange={(event) => onEngineChange(event.target.value)}
        >
          <EngineOptions engines={workspace.engines} />
        </Select>
      </Field>
      {warning && (
        <p role="status" className="rounded-lg bg-amber-500/10 p-2.5 text-sm">
          {warning}
        </p>
      )}
    </>
  );
}

/** Preselects an engine that can run now, and the model it runs. An engine whose
 * model is registered comes first, so that the pair fits together. */
export function defaultTarget({
  models,
  engines,
}: Pick<Workspace, "models" | "engines">): {
  modelId: string;
  engineId: string;
} {
  const usable = engines.filter((item) => !item.unavailable_reason);
  const modelOf = (engine: InferenceEngine | undefined) =>
    models.find((item) => item.hf_model_id && item.hf_model_id === engine?.model_path);
  const engine = usable.find(modelOf) ?? usable[0] ?? engines[0];
  const model = modelOf(engine) ?? models[0];
  return { modelId: model?.id ?? "", engineId: engine?.id ?? "" };
}
