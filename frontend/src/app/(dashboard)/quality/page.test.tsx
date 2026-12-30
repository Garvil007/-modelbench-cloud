import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import QualityEvaluationPage from "./page";

const DATASET = {
  id: "ds-1",
  name: "facts",
  description: null,
  content_sha256: "abc123",
  example_count: 2,
  expected_output_count: 2,
  reference_answer_count: 0,
  structured_count: 0,
  created_at: "2026-01-01T00:00:00Z",
};

const metric = (mean: number | null, n: number) => ({ mean, n });

function makeRun(id: string, overrides: object = {}) {
  return {
    id,
    name: id,
    model_id: "m-1",
    inference_engine_id: "e-1",
    dataset_id: "ds-1",
    baseline_run_id: null,
    judge_engine_id: null,
    quantization: null,
    temperature: 0,
    top_p: 1,
    max_output_tokens: 256,
    seed: 42,
    consistency_samples: 1,
    semantic_enabled: true,
    status: "completed",
    current_phase: null,
    total_examples: 2,
    completed_examples: 2,
    error_message: null,
    environment: null,
    summary: {
      total: 2,
      outcomes: { passed: 1, failed: 1, unscored: 0, error: 0 },
      truncated: 0,
      metrics: { exact_match: metric(0.5, 2), semantic_similarity: metric(null, 0) },
      latency_ms: { mean: 10, p50: 10, p95: 12, n: 2 },
    },
    created_at: "2026-01-01T00:00:00Z",
    started_at: null,
    completed_at: null,
    ...overrides,
  };
}

function makeResponse(text: string, outcome: string) {
  return {
    position: 0,
    response_text: text,
    extra_samples: [],
    latency_ms: 10,
    tokens_generated: 1,
    finish_reason: "stop",
    error: null,
    outcome,
    failure_reasons: outcome === "failed" ? ["exact_match_failed"] : [],
    metrics: { exact_match: outcome === "passed" },
    judge: null,
  };
}

const EXAMPLE = {
  id: "ex-1",
  position: 0,
  prompt: "Capital of France?",
  expected_output: "Paris",
  reference_answer: null,
  metadata: null,
};

let routes: Record<string, unknown>;
let posted: { path: string; body: unknown }[];

beforeEach(() => {
  posted = [];
  routes = {
    "/api/v1/models": [{ id: "m-1", name: "tiny" }],
    "/api/v1/engines": [
      { id: "e-1", name: "local", engine_type: "vllm", is_active: true, is_demo: false },
    ],
    "/api/v1/quantization-comparisons/supported-configs": {
      engine_type: "vllm",
      supported_methods: ["awq"],
      notes: "",
    },
    "/api/v1/evaluation-datasets": [DATASET],
    "/api/v1/evaluation-datasets/ds-1/examples": { items: [EXAMPLE], total: 1 },
    "/api/v1/evaluations": [makeRun("run-new"), makeRun("run-old")],
    "/api/v1/evaluations/run-new/responses": {
      items: [{ example: EXAMPLE, response: makeResponse("Lyon", "failed") }],
      total: 1,
    },
    "/api/v1/evaluations/run-new/comparison": {
      run: makeRun("run-new"),
      baseline: makeRun("run-old"),
      verdict: "no_clear_change",
      p_value: 1,
      paired_examples: 2,
      checked_examples: 2,
      regressed: 1,
      fixed: 0,
      identical_responses: 1,
      errors: 0,
      baseline_errors: 0,
      warnings: [],
      metrics: [],
    },
    "/api/v1/evaluations/run-new/comparison/examples": {
      items: [
        {
          example: EXAMPLE,
          response: makeResponse("Lyon", "failed"),
          baseline: makeResponse("Paris", "passed"),
        },
      ],
      total: 1,
    },
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url).pathname;
      if (init?.method === "POST") {
        posted.push({ path, body: JSON.parse(String(init.body)) });
        const created =
          path === "/api/v1/evaluations"
            ? makeRun("run-started", { status: "failed", summary: null })
            : { ...DATASET, id: "ds-2", name: "uploaded" };
        return Response.json({ success: true, data: created, error: null });
      }
      return path in routes
        ? Response.json({ success: true, data: routes[path], error: null })
        : Response.json(
            { success: false, data: null, error: "missing" },
            { status: 404 }
          );
    })
  );
});

afterEach(() => vi.unstubAllGlobals());

describe("QualityEvaluationPage", () => {
  it("shows metrics with coverage, failed examples and a side-by-side comparison", async () => {
    render(<QualityEvaluationPage />);
    fireEvent.click(await screen.findByRole("button", { name: /run-new/ }));

    expect(await screen.findByText("50.0%")).toBeInTheDocument();
    expect(screen.getAllByText("Measured on 2 of 2").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Not measured").length).toBeGreaterThan(0);
    expect(await screen.findByText("Failed examples (1)")).toBeInTheDocument();
    expect(await screen.findByText("Lyon")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Baseline"), { target: { value: "run-old" } });

    expect(await screen.findByText("Side-by-side responses (1)")).toBeInTheDocument();
    expect(await screen.findByText(/1 went from pass to fail/)).toBeInTheDocument();
    expect(screen.getAllByText("Lyon")).toHaveLength(2);
  });

  it("keeps an unselected run up to date so it can become a baseline", async () => {
    routes["/api/v1/evaluations"] = [
      makeRun("run-new"),
      makeRun("run-old", { status: "running", summary: null }),
    ];
    routes["/api/v1/evaluations/run-old"] = makeRun("run-old");
    render(<QualityEvaluationPage />);

    expect(await screen.findByRole("option", { name: "run-old" })).toBeInTheDocument();
  });

  it("does not start a run with an empty numeric setting", async () => {
    render(<QualityEvaluationPage />);
    fireEvent.change(await screen.findByLabelText("Seed"), { target: { value: "" } });
    expect(screen.getByRole("button", { name: "Run 2 examples" })).toBeDisabled();
  });

  it("starts a run with reproducible defaults", async () => {
    render(<QualityEvaluationPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Run 2 examples" }));

    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]).toMatchObject({
      path: "/api/v1/evaluations",
      body: { dataset_id: "ds-1", temperature: 0, seed: 42, judge_engine_id: null },
    });
  });

  it("creates a dataset from an uploaded file", async () => {
    routes["/api/v1/evaluation-datasets"] = [];
    render(<QualityEvaluationPage />);
    const jsonl = '{"prompt": "hi"}\n';

    fireEvent.change(await screen.findByLabelText("Upload a JSONL file"), {
      target: { files: [new File([jsonl], "uploaded.jsonl")] },
    });
    await waitFor(() =>
      expect(screen.getByLabelText("Dataset name")).toHaveValue("uploaded")
    );
    fireEvent.click(screen.getByRole("button", { name: "Save dataset" }));

    await waitFor(() =>
      expect(posted[0]).toEqual({
        path: "/api/v1/evaluation-datasets",
        body: { name: "uploaded", jsonl },
      })
    );
    expect(await screen.findByLabelText("Evaluation dataset")).toHaveValue("ds-2");
  });
});
