import type { InferenceEngine } from "@/lib/inference-types";

/** The engine to preselect: one that can run now, if there is one. */
export function defaultEngineId(engines: InferenceEngine[]): string {
  return (engines.find((engine) => !engine.unavailable_reason) ?? engines[0])?.id ?? "";
}

/** `<option>`s for an engine select. Engines that cannot run now say why. */
export function EngineOptions({ engines }: { engines: InferenceEngine[] }) {
  return engines.map((engine) => (
    <option
      key={engine.id}
      value={engine.id}
      disabled={Boolean(engine.unavailable_reason)}
    >
      {engine.name} ({engine.engine_type})
      {engine.unavailable_reason ? ` — ${engine.unavailable_reason}` : ""}
    </option>
  ));
}
