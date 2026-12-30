import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { BenchmarkResult } from "@/lib/benchmark-types";
import { BenchmarkResultsView } from "./benchmark-results";

const TIMES = { avg: 100, p50: 90, p90: 120, p95: 130, p99: 140 };
const timings = (prefix: string, scale: number) =>
  Object.fromEntries(
    Object.entries(TIMES).map(([key, ms]) => [`${prefix}_${key}_ms`, ms * scale])
  );

function result(fields: Partial<BenchmarkResult>): BenchmarkResult {
  return {
    total_requests: 4,
    successful_requests: 4,
    failed_requests: 0,
    error_rate: 0,
    total_tokens_generated: 64,
    input_token_count: 32,
    duration_seconds: 2,
    throughput_tokens_per_sec: 32,
    total_tokens_per_sec: 48,
    requests_per_sec: 2,
    queue_wait_avg_ms: 5,
    queue_wait_p95_ms: 9,
    hardware_metadata: { token_counts: "engine" },
    ...timings("latency", 1),
    ...timings("ttft", 0.1),
    ...fields,
  } as BenchmarkResult;
}

describe("BenchmarkResultsView", () => {
  it("shows what was measured and where the token counts come from", () => {
    render(<BenchmarkResultsView result={result({})} isDemo={false} />);

    expect(screen.getByText("32.0 tok/s")).toBeInTheDocument();
    expect(screen.getByText("130 ms")).toBeInTheDocument();
    expect(screen.getByText(/engine's tokenizer/)).toBeInTheDocument();
    expect(screen.queryByText("Demo data")).not.toBeInTheDocument();
  });

  it("never shows a zero for something that was not measured", () => {
    const failed = result({
      successful_requests: 0,
      error_rate: 1,
      throughput_tokens_per_sec: 0,
      hardware_metadata: null,
      ...timings("latency", 0),
      ...timings("ttft", 0),
    });
    render(<BenchmarkResultsView result={failed} isDemo />);

    expect(screen.queryByText("0 ms")).not.toBeInTheDocument();
    expect(screen.queryByText("0.0 tok/s")).not.toBeInTheDocument();
    expect(screen.getByText("100.0%")).toBeInTheDocument();
    expect(screen.getByText(/estimated from the text length/)).toBeInTheDocument();
    expect(screen.getByText("Demo data")).toBeInTheDocument();
  });
});
