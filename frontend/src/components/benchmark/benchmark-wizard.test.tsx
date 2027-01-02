import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Workspace } from "@/hooks/use-workspace";
import type { BenchmarkJob } from "@/lib/benchmark-types";
import { repeatBenchmark } from "@/lib/rerun";
import type { SpeculativeDecoding } from "@/lib/speculative-types";
import { BenchmarkWizard } from "./benchmark-wizard";
import { SpeculativeSummary } from "./speculative-summary";

const WORKSPACE = {
  models: [{ id: "m-1", name: "tiny", hf_model_id: "org/tiny", architecture: "X" }],
  engines: [{ id: "e-1", name: "server", engine_type: "vllm", model_path: "org/tiny" }],
  allEngines: [],
} as unknown as Workspace;

const CAPABILITY = {
  engine_type: "vllm",
  is_supported: true,
  engine_version: null,
  checked_versions: ["0.36.0"],
  methods: [
    { method: "eagle3", label: "EAGLE-3", status: "supported", detail: "" },
    { method: "medusa", label: "Medusa", status: "unsupported", detail: "" },
  ],
  options: [],
  notes: "Set when the server starts.",
  hardware: "",
  acceptance_metrics: null,
};
const VALID = {
  is_valid: true,
  compatibility: "supported",
  issues: [],
  notes: [],
  target_model: "org/tiny",
  launch_command: "vllm serve org/tiny",
};
const MISSING_DRAFT = {
  ...VALID,
  is_valid: false,
  issues: [{ field: "draft_model", message: "EAGLE-3 needs a draft model" }],
  launch_command: null,
};
const SAVED = {
  enabled: true,
  method: "eagle3",
  target_model: "org/tiny",
  target_revision: null,
  draft_model: "org/draft",
  draft_revision: null,
  num_speculative_tokens: 3,
  engine_options: {},
  hardware_requirements: { min_gpu_memory_gb: null },
  compatibility: "supported",
  compatibility_notes: [],
} satisfies SpeculativeDecoding;

let capability: object;
let detection: object;
const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
  let data: object = capability;
  if (url.includes("/detect")) data = detection;
  else if (url.includes("/validate")) {
    const { speculative_decoding: sent } = JSON.parse(String(init?.body));
    data = sent.draft_model ? VALID : MISSING_DRAFT;
  }
  return Response.json({ success: true, data, error: null });
});

beforeEach(() => {
  capability = CAPABILITY;
  fetchMock.mockClear();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

function open(engines = WORKSPACE.engines) {
  const onStart = vi.fn();
  render(
    <BenchmarkWizard
      workspace={{ ...WORKSPACE, engines }}
      gpuDevices={[]}
      submitting={false}
      onStart={onStart}
    />
  );
  return onStart;
}
const startButton = () => screen.getByRole("button", { name: "Start benchmark" });
const enable = () =>
  fireEvent.click(screen.getByRole("checkbox", { name: /speculative decoding/ }));

it("starts a standard run as before, without asking about speculative decoding", () => {
  const onStart = open();
  fireEvent.click(startButton());

  expect(onStart).toHaveBeenCalledOnce();
  expect(onStart.mock.calls[0][0]).not.toHaveProperty("speculative_decoding");
  expect(fetchMock).not.toHaveBeenCalled();
});

it("says what is missing and starts only a configuration that passed", async () => {
  const onStart = open();
  enable();
  expect(startButton()).toBeDisabled();
  await screen.findByText("EAGLE-3 needs a draft model");
  expect(startButton()).toBeDisabled();

  fireEvent.change(screen.getByLabelText("Draft model"), {
    target: { value: " org/draft " },
  });
  await screen.findByText("vllm serve org/tiny");
  await waitFor(() => expect(startButton()).toBeEnabled());
  fireEvent.click(startButton());

  expect(onStart).toHaveBeenCalledWith(
    expect.objectContaining({
      speculative_decoding: expect.objectContaining({
        enabled: true,
        method: "eagle3",
        target_model: null,
        draft_model: "org/draft",
        num_speculative_tokens: 3,
      }),
    })
  );
});

it("marks methods the engine cannot run", async () => {
  open();
  enable();
  expect(
    await screen.findByRole("option", { name: "Medusa — not supported" })
  ).toBeInTheDocument();
});

it("offers no settings for an engine without support, and keeps standard runs possible", async () => {
  capability = { ...CAPABILITY, is_supported: false, notes: "Cannot do this." };
  open();
  enable();
  expect(await screen.findByText("Cannot do this.")).toBeInTheDocument();
  expect(screen.queryByLabelText("Draft model")).not.toBeInTheDocument();
  expect(startButton()).toBeDisabled();

  enable();
  expect(startButton()).toBeEnabled();
});

it("never presents an unreported setting of the server as known", async () => {
  detection = {
    engine_id: "e-1",
    is_active: true,
    source: "/metrics",
    engine_version: "0.36.0",
    method: null,
    draft_model: null,
    num_speculative_tokens: 3,
    is_synthetic: null,
    has_acceptance_metrics: true,
    detail: "Only the metrics were readable.",
  };
  open();
  enable();
  await act(async () =>
    fireEvent.click(screen.getByRole("button", { name: "Check the running server" }))
  );
  expect(await screen.findByText("Speculative decoding is on")).toBeInTheDocument();
  expect(
    screen.getByText(/method not reported, draft model not reported, 3 tokens/)
  ).toBeInTheDocument();
  expect(
    fetchMock.mock.calls.some(([url]) => url.includes("engine_version=0.36.0"))
  ).toBe(true);
});

it("does not blame another engine for a failed check", async () => {
  detection = {};
  open([...WORKSPACE.engines, { ...WORKSPACE.engines[0], id: "e-2", name: "other" }]);
  enable();
  await screen.findByText("EAGLE-3 needs a draft model");
  fetchMock.mockImplementationOnce(async () =>
    Response.json({ success: false, data: null, error: "No answer" }, { status: 503 })
  );
  fireEvent.click(screen.getByRole("button", { name: "Check the running server" }));
  expect(await screen.findByText("No answer")).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Inference engine"), {
    target: { value: "e-2" },
  });
  await waitFor(() => expect(screen.queryByText("No answer")).not.toBeInTheDocument());
});

it("asks for an engine instead of checking forever without one", () => {
  open([]);
  enable();
  expect(screen.getByText("Choose a model and an engine first.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Check the running server" })).toBeDisabled();
  expect(fetchMock).not.toHaveBeenCalled();
});

it("repeats a run with the same speculative settings", () => {
  const job = { speculative_decoding: SAVED } as unknown as BenchmarkJob;
  const { speculative_decoding: again } = repeatBenchmark(job);
  expect(again).toMatchObject({ method: "eagle3", draft_model: "org/draft" });
  expect(again).not.toHaveProperty("compatibility");
  expect(repeatBenchmark({} as BenchmarkJob)).not.toHaveProperty("speculative_decoding");
});

it("separates what the server confirmed from what the user stated", () => {
  const proof = {
    engine_version: "0.36.0",
    source: "/metrics",
    verified: ["num_speculative_tokens"],
    unconfirmed: ["method", "draft_model"],
    undeclared: ["eagle_topk", "rejection_sample_method"],
    engine_options: { eagle_topk: 4 },
  };
  const { rerender } = render(
    <SpeculativeSummary settings={SAVED} metadata={{ speculative_decoding: proof }} />
  );
  expect(screen.getByText("Partly confirmed by the server")).toBeInTheDocument();
  expect(
    screen.getByText(
      /also uses branches per step 4, lossy acceptance \(answers can change\), which/
    )
  ).toBeInTheDocument();
  expect(screen.getByText(/Only stated by you: method, draft model/)).toBeInTheDocument();

  rerender(<SpeculativeSummary settings={SAVED} metadata={null} />);
  expect(screen.getByText("Not confirmed by the worker")).toBeInTheDocument();
});
