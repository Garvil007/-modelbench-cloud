import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Workspace } from "@/hooks/use-workspace";
import { QuantizationForm } from "./quantization-form";

const WORKSPACE = {
  models: [{ id: "m-1", name: "tiny" }],
  engines: [{ id: "e-1", name: "gguf", engine_type: "llamacpp", is_active: true }],
  allEngines: [],
} as unknown as Workspace;

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      Response.json({
        success: true,
        data: {
          engine_type: "llamacpp",
          supported_methods: ["fp16", "q8_0", "q4_k_m", "q2_k"],
          notes: "Runs GGUF files.",
        },
        error: null,
      })
    )
  );
});

afterEach(() => vi.unstubAllGlobals());

it("offers and starts only what the engine can run", async () => {
  const onStart = vi.fn();
  render(<QuantizationForm workspace={WORKSPACE} submitting={false} onStart={onStart} />);
  await screen.findByText("Runs GGUF files.");

  expect(screen.queryByRole("checkbox", { name: "INT8" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("checkbox", { name: "GGUF Q2_K" }));
  fireEvent.click(screen.getByRole("button", { name: /start|run|compare/i }));

  expect(onStart).toHaveBeenCalledWith(
    expect.objectContaining({
      quantization_methods: ["fp16", "q8_0", "q4_k_m", "q2_k"],
      baseline_quantization: "fp16",
    })
  );
});
