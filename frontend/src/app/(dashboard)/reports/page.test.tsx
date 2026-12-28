import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ReportsPage from "./page";

function makeRun(id: string, model: string, isDemo = false) {
  return {
    id,
    model,
    engine: "local",
    quantization: "int8",
    concurrency: 2,
    is_demo: isDemo,
    created_at: "2026-12-28T09:00:00Z",
  };
}

function makeReport(id: string, title: string, isDemo = false) {
  return {
    id,
    job_id: "job-1",
    title,
    summary: "",
    created_at: "2026-12-28T10:00:00Z",
    is_demo: isDemo,
    model: "tiny",
    engine: "local",
    engine_type: "vllm",
    quantization: "int8",
    hardware: "Test GPU",
    benchmark_completed_at: "2026-12-28T09:05:00Z",
    has_baseline: true,
    file_name: `file-${id}`,
    sections: [
      { title: "Latency", rows: [{ label: "Latency P95", value: "1,005.0 ms" }], note: null },
    ],
    baseline_label: "tiny · local · FP32",
    baseline_note: "Compared with the baseline chosen.",
    baseline_differences: ["quantization: INT8 here, FP32 in the baseline"],
    comparison: [
      {
        label: "Output throughput",
        baseline: "20.00 tokens/s",
        current: "25.20 tokens/s",
        change: "+26.0%",
        verdict: "better",
      },
    ],
    observations: [
      {
        severity: "warning",
        title: "Some requests failed",
        detail: "1 of 4 requests failed.",
        recommendations: [],
        caveat: null,
      },
    ],
    notes: ["Token counts are estimated."],
  };
}

const REPORTS = [makeReport("r-1", "Real report"), makeReport("r-2", "Mock report", true)];

let runs: ReturnType<typeof makeRun>[];
let requested: URL[];
let posted: unknown[];
let isDownloadBroken: boolean;

function respond(data: unknown) {
  return Response.json({ success: true, data, error: null });
}

beforeEach(() => {
  runs = [
    makeRun("job-1", "tiny"),
    makeRun("job-2", "large"),
    makeRun("job-3", "fake", true),
  ];
  requested = [];
  posted = [];
  isDownloadBroken = false;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input);
      requested.push(url);
      if (init?.method === "POST") {
        posted.push(JSON.parse(String(init.body)));
        return respond(REPORTS[0]);
      }
      if (url.pathname.endsWith("/download")) {
        return isDownloadBroken
          ? Response.json(
              { success: false, data: null, error: "Report not found" },
              { status: 404 }
            )
          : new Response("content");
      }
      if (url.pathname === "/api/v1/analytics/runs") {
        return respond({ runs, total: runs.length });
      }
      const report = REPORTS.find(({ id }) => url.pathname.endsWith(id));
      return respond(report ?? { items: REPORTS, total: REPORTS.length });
    })
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ReportsPage", () => {
  it("opens a report from the history with its metadata, comparison and notes", async () => {
    render(<ReportsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Real report" }));

    const details = await screen.findByRole("article", { name: "Report details" });
    expect(within(details).getByText("1,005.0 ms")).toBeInTheDocument();
    expect(within(details).getByText("+26.0%")).toBeInTheDocument();
    expect(within(details).getByText("Some requests failed")).toBeInTheDocument();
    expect(within(details).getByText(/INT8 here, FP32/)).toBeInTheDocument();
    expect(within(details).queryByText("Demo data")).not.toBeInTheDocument();
  });

  it("labels demo reports in the history and in the details", async () => {
    render(<ReportsPage />);
    const button = await screen.findByRole("button", { name: "Mock report" });
    expect(screen.getAllByText("Demo data")).toHaveLength(1);

    fireEvent.click(button);

    expect(
      await screen.findByText(/These are not real benchmark measurements/)
    ).toBeInTheDocument();
  });

  it("sends the search and filters to the API", async () => {
    render(<ReportsPage />);
    await screen.findByRole("button", { name: "Real report" });

    fireEvent.change(screen.getByLabelText("Search"), { target: { value: " tiny " } });
    fireEvent.change(screen.getByLabelText("Engine type"), { target: { value: "vllm" } });
    fireEvent.change(screen.getByLabelText("Data"), { target: { value: "false" } });

    await waitFor(() =>
      expect(Object.fromEntries(requested.at(-1)!.searchParams)).toEqual({
        search: "tiny",
        engine_type: "vllm",
        is_demo: "false",
        skip: "0",
        limit: "10",
      })
    );
  });

  it("generates a report and offers only baselines of the same kind of data", async () => {
    render(<ReportsPage />);
    const job = await screen.findByLabelText("Completed benchmark");
    const submit = screen.getByRole("button", { name: "Generate report" });
    expect(submit).toBeDisabled();

    fireEvent.change(job, { target: { value: "job-1" } });
    const baseline = screen.getByLabelText("Baseline (optional)");
    const options = within(baseline).getAllByRole("option") as HTMLOptionElement[];
    expect(options.map((option) => option.value)).toEqual(["", "job-2"]);
    fireEvent.change(baseline, { target: { value: "job-2" } });
    fireEvent.click(submit);

    expect(
      await screen.findByRole("article", { name: "Report details" })
    ).toBeInTheDocument();
    expect(posted).toEqual([{ job_id: "job-1", baseline_job_id: "job-2" }]);
  });

  it("saves the file under the report's name and shows a failed download", async () => {
    const saved: string[] = [];
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:file");
    vi.spyOn(URL, "revokeObjectURL").mockReturnValue();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      saved.push(this.download);
    });
    render(<ReportsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Real report" }));

    fireEvent.click(await screen.findByRole("button", { name: "Download CSV" }));
    await waitFor(() => expect(saved).toEqual(["file-r-1.csv"]));

    isDownloadBroken = true;
    fireEvent.click(await screen.findByRole("button", { name: "Download PDF" }));
    expect(await screen.findByText("Report not found")).toBeInTheDocument();
    expect(saved).toHaveLength(1);
  });

  it("explains what to do when there is no completed benchmark", async () => {
    runs = [];
    render(<ReportsPage />);
    expect(await screen.findByText("No completed benchmarks")).toBeInTheDocument();
  });
});
