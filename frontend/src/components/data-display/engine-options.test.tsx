import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { describeProblem } from "@/components/layout/system-status";
import type { InferenceEngine } from "@/lib/inference-types";
import { defaultTarget } from "@/components/forms/run-target";
import { EngineOptions } from "./engine-options";

const engine = (id: string, unavailable_reason: string | null) =>
  ({ id, name: id, engine_type: "transformers", unavailable_reason }) as InferenceEngine;

describe("engine choice", () => {
  it("does not offer a GPU engine while no GPU worker is connected", () => {
    const engines = [engine("gpu", "No GPU worker is connected"), engine("cpu", null)];
    render(
      <select defaultValue={defaultTarget({ models: [], engines }).engineId}>
        <EngineOptions engines={engines} />
      </select>
    );

    expect(screen.getByRole("combobox")).toHaveValue("cpu");
    expect(screen.getByRole("option", { name: /gpu.*No GPU worker/ })).toBeDisabled();
  });
});

describe("describeProblem", () => {
  const healthy = {
    status: "ok",
    database: true,
    redis: true,
    worker: true,
    gpu_worker: false,
  } as const;

  it("treats a missing GPU worker as normal and a missing CPU worker as a problem", () => {
    expect(describeProblem(healthy)).toBeNull();
    expect(describeProblem({ ...healthy, worker: false })).toContain(
      "No worker is connected"
    );
  });
});
