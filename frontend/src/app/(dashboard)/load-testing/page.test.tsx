import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import LoadTestingPage from "./page";

function makeRun(id: string, status: string, overrides: object = {}) {
  return {
    id,
    model_id: "m-1",
    inference_engine_id: "e-1",
    name: id,
    concurrency_levels: [1, 4],
    input_tokens: 64,
    output_tokens: 32,
    num_requests: 7,
    max_output_tokens: 32,
    temperature: 0.2,
    prompt_dataset: "coding",
    current_concurrency: status === "running" ? 4 : null,
    status,
    attempt: 1,
    error_message: null,
    created_at: "2026-12-28T09:00:00Z",
    started_at: null,
    completed_at: null,
    ...overrides,
  };
}

let runs: ReturnType<typeof makeRun>[];
let posted: { path: string; body: unknown }[];
let answerPost: () => Promise<void>;

beforeEach(() => {
  posted = [];
  answerPost = () => Promise.resolve();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const path = new URL(url).pathname;
      const reply = (data: unknown) =>
        Response.json({ success: true, data, error: null });
      if (init?.method === "POST") {
        posted.push({ path, body: init.body ? JSON.parse(String(init.body)) : null });
        await answerPost();
        return reply(makeRun("repeated", "queued"));
      }
      if (path === "/api/v1/models") return reply([{ id: "m-1", name: "tiny" }]);
      if (path === "/api/v1/engines") {
        return reply([
          {
            id: "e-1",
            name: "local",
            engine_type: "vllm",
            is_active: true,
            is_demo: false,
          },
        ]);
      }
      if (path.endsWith("/concurrency-options")) return reply([1, 4]);
      if (path === "/api/v1/load-tests") return reply(runs);
      if (path.endsWith("/results")) return reply({ load_test: runs[0], levels: [] });
      return reply(
        runs.find((run) => path.endsWith(run.id)) ?? makeRun("repeated", "queued")
      );
    })
  );
});

afterEach(() => vi.unstubAllGlobals());

it("shows a running test again after a reload, so it can be cancelled", async () => {
  runs = [makeRun("night-run", "running", { attempt: 2 })];
  window.history.replaceState(null, "", "/load-testing?run=night-run");

  render(<LoadTestingPage />);
  fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

  expect(posted[0].path).toBe("/api/v1/load-tests/night-run/cancel");
  expect(screen.getByText("Concurrency 4")).toHaveAttribute("aria-current", "step");
  expect(screen.getByText(/another one continued/)).toBeInTheDocument();
});

it("opens an unfinished test from the list", async () => {
  runs = [makeRun("night-run", "running")];
  render(<LoadTestingPage />);

  fireEvent.click(
    await screen.findByRole("button", { name: "Show progress of night-run" })
  );

  expect(await screen.findByText("Live progress: night-run")).toBeInTheDocument();
  expect(window.location.search).toBe("?run=night-run");
});

it("repeats a failed test once, with the same settings", async () => {
  runs = [makeRun("lost", "failed", { error_message: "The worker stopped" })];
  window.history.replaceState(null, "", "/load-testing?run=lost");
  let finish = () => {};
  answerPost = () => new Promise((resolve) => (finish = resolve));

  render(<LoadTestingPage />);
  const button = await screen.findByRole("button", { name: "Run again" });
  expect(screen.getByText("The worker stopped")).toBeInTheDocument();
  fireEvent.click(button);
  fireEvent.click(button);

  expect(posted).toHaveLength(1);
  expect(posted[0]).toMatchObject({
    path: "/api/v1/load-tests",
    body: {
      model_id: "m-1",
      inference_engine_id: "e-1",
      concurrency_levels: [1, 4],
      num_requests: 7,
      temperature: 0.2,
      prompt_dataset: "coding",
    },
  });
  finish();
  expect(await screen.findByText("Live progress: repeated")).toBeInTheDocument();
});
