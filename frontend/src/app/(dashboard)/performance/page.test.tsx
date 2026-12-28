import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import PerformancePage from "./page";

function makeRun(id: string, overrides: object = {}) {
  return {
    id,
    created_at: "2026-01-01T00:00:00Z",
    source: "benchmark",
    model_id: "m-1",
    model: "tiny",
    engine_id: "e-1",
    engine: "local",
    engine_type: "transformers",
    quantization: null,
    hardware: "CPU, 8 cores",
    workload: "general, 64 in / 32 out tokens",
    input_tokens: 64,
    max_output_tokens: 32,
    concurrency: 1,
    total_requests: 10,
    successful_requests: 10,
    failed_requests: 0,
    error_rate: 0,
    throughput_tokens_per_sec: 50,
    requests_per_sec: 1,
    latency_avg_ms: 900,
    latency_p50_ms: 900,
    latency_p95_ms: 1500,
    ttft_avg_ms: 100,
    ttft_p50_ms: 100,
    ttft_p95_ms: 120,
    time_per_output_token_ms: 20,
    queue_wait_avg_ms: 0,
    queue_wait_p95_ms: 0,
    gpu_memory_mb: null,
    gpu_memory_source: null,
    gpu_memory_percent: null,
    gpu_utilization_percent: null,
    process_memory_mb: 900,
    quality: [],
    ...overrides,
  };
}

const stat = (median: number) => ({ median, min: median, max: median, runs: 1 });

const COMPARISON = {
  group_by: "model",
  groups: [
    { key: "large", run_count: 1, metrics: { throughput_tokens_per_sec: stat(25) } },
    { key: "tiny", run_count: 1, metrics: { throughput_tokens_per_sec: stat(50) } },
  ],
  warnings: ["The groups also differ in concurrency."],
  insights: [
    {
      rule: "high_ttft",
      severity: "warning",
      title: "Slow time to first token",
      subject: "large · local",
      explanation: "The slowest 5% of requests waited at least 2.00 s.",
      evidence: [{ label: "TTFT P95", value: "2.00 s", threshold: "1.00 s" }],
      recommendations: ["Prompt processing: retest with shorter prompts."],
      caveat: null,
      run_ids: ["run-large"],
    },
  ],
  checks: [
    { rule: "high_ttft", label: "Time to first token", status: "triggered", detail: "" },
    { rule: "high_memory", label: "GPU memory", status: "not_measured", detail: "No samples." },
  ],
};

let runs: object[];
let total: number;
let posted: { run_ids: string[]; group_by: string }[];
let requested: string[];

beforeEach(() => {
  runs = [makeRun("run-tiny"), makeRun("run-large", { model: "large", concurrency: 4 })];
  total = 2;
  posted = [];
  requested = [];
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  );
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      requested.push(url);
      if (init?.method === "POST") {
        posted.push(JSON.parse(String(init.body)));
        return Response.json({ success: true, data: COMPARISON, error: null });
      }
      return Response.json({ success: true, data: { runs, total }, error: null });
    })
  );
});

afterEach(() => vi.unstubAllGlobals());

const lastPost = () => posted[posted.length - 1];

describe("PerformancePage", () => {
  it("explains each insight with its measured value and limit", async () => {
    render(<PerformancePage />);

    expect(await screen.findByText("Slow time to first token")).toBeInTheDocument();
    expect(screen.getByText("(limit 1.00 s)")).toBeInTheDocument();
    expect(screen.getByText(/retest with shorter prompts/)).toBeInTheDocument();
    expect(screen.getByText("What was checked (1 not measured)")).toBeInTheDocument();
  });

  it("scopes the comparison to the filters and the chosen dimension", async () => {
    render(<PerformancePage />);
    fireEvent.change(await screen.findByLabelText("Model"), { target: { value: "large" } });
    fireEvent.change(screen.getByLabelText("Compare by"), { target: { value: "engine" } });

    await waitFor(() =>
      expect(lastPost()).toEqual({ run_ids: ["run-large"], group_by: "engine" })
    );
  });

  it("compares only the selected runs", async () => {
    render(<PerformancePage />);
    fireEvent.click(await screen.findByLabelText(/Compare tiny/));

    await waitFor(() => expect(lastPost().run_ids).toEqual(["run-tiny"]));
    expect(screen.getByText(/Using 1 selected of 2 matching runs/)).toBeInTheDocument();
  });

  it("does not silently widen the scope when filters hide the selection", async () => {
    render(<PerformancePage />);
    fireEvent.click(await screen.findByLabelText(/Compare tiny/));
    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "large" } });

    expect(await screen.findByText("Your selected runs are hidden by the filters")).toBeVisible();
    fireEvent.click(screen.getAllByRole("button", { name: "Clear selection" })[0]);
    await waitFor(() => expect(lastPost().run_ids).toEqual(["run-large"]));
  });

  it("selects the runs behind an insight", async () => {
    render(<PerformancePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Show this run" }));
    await waitFor(() => expect(lastPost().run_ids).toEqual(["run-large"]));
  });

  it("shows the change from a chosen baseline", async () => {
    render(<PerformancePage />);
    fireEvent.click(await screen.findByRole("tab", { name: "Compare" }));

    const row = (name: RegExp) =>
      within(screen.getByRole("rowheader", { name }).closest("tr") as HTMLElement);
    expect(await screen.findByText("The groups also differ in concurrency.")).toBeVisible();
    expect(row(/^tiny/).getByText("+100.0%")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Baseline"), { target: { value: "tiny" } });
    expect(row(/^large/).getByText("-50.0%")).toBeInTheDocument();
  });

  it("requests the chosen date range and says when runs were cut off", async () => {
    total = 5000;
    render(<PerformancePage />);
    expect(await screen.findByText(/Showing the latest 2 of 5000 runs/)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Date range"), { target: { value: "7" } });
    await waitFor(() => expect(requested.some((url) => url.includes("days=7"))).toBe(true));
  });

  it("points to the Benchmark Lab when there are no runs", async () => {
    runs = [];
    total = 0;
    render(<PerformancePage />);
    expect(await screen.findByText("No completed runs in this period")).toBeInTheDocument();
    expect(posted).toEqual([]);
  });
});
