import { describe, expect, it } from "vitest";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import { defaultTarget, targetWarning } from "./run-target";

const model = (id: string, hf_model_id: string | null) =>
  ({ id, hf_model_id }) as RegisteredModel;
const engine = (
  id: string,
  model_path: string | null,
  unavailable_reason: string | null = null
) => ({ id, model_path, unavailable_reason }) as InferenceEngine;

describe("run target", () => {
  it("warns when the engine runs another model than the selected one", () => {
    expect(targetWarning(model("m", "a/one"), engine("e", "a/two"))).toContain("a/two");
    expect(targetWarning(model("m", "a/one"), engine("e", "a/one"))).toBeNull();
    expect(targetWarning(model("m", null), engine("e", "a/two"))).toBeNull();
  });

  it("preselects an engine that can run, with its own model", () => {
    const target = defaultTarget({
      models: [model("m1", "a/one"), model("m2", "a/two")],
      engines: [
        engine("gpu", "a/one", "No GPU worker"),
        engine("server", null),
        engine("cpu", "a/two"),
      ],
    });
    expect(target).toEqual({ modelId: "m2", engineId: "cpu" });
  });
});
