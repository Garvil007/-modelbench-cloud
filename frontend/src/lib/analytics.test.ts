import { describe, expect, it } from "vitest";
import {
  applyFilters,
  assignSlots,
  bestRun,
  configLabel,
  distinctValues,
  mixtureNote,
  quantizationTable,
  scalingSeries,
  toRows,
  trendSeries,
} from "./analytics";
import type { AnalyticsRun } from "./analytics-types";

function makeRun(overrides: Partial<AnalyticsRun> = {}): AnalyticsRun {
  return {
    id: "r",
    created_at: "2026-01-01T00:00:00Z",
    model: "tiny",
    engine: "local",
    quantization: null,
    hardware: "CPU",
    workload: "general",
    concurrency: 1,
    throughput_tokens_per_sec: 100,
    latency_p95_ms: 1000,
    ttft_p95_ms: 100,
    error_rate: 0,
    quality: [],
    ...overrides,
  } as AnalyticsRun;
}

describe("speculative decoding", () => {
  const runs = [
    makeRun({ quantization: "awq", decoding: "Standard", concurrency: 1 }),
    makeRun({ quantization: "awq", decoding: "EAGLE-3, 3 tokens", concurrency: 2 }),
  ];

  it("is never joined with standard runs", () => {
    expect(trendSeries(runs, "model", "latency_p95_ms")).toHaveLength(2);
    expect(scalingSeries(runs, "model", "latency_p95_ms")).toHaveLength(0);
    expect(quantizationTable(runs, "latency_p95_ms").bases).toEqual([
      "tiny · local",
      "tiny · local · EAGLE-3, 3 tokens",
    ]);
    expect(mixtureNote(runs)).toContain("standard and speculative decoding");
  });

  it("is named in the label, which stays the same for standard runs", () => {
    expect(runs.map(configLabel)).toEqual([
      "tiny · local · AWQ",
      "tiny · local · AWQ · EAGLE-3, 3 tokens",
    ]);
  });
});

describe("applyFilters", () => {
  it("combines filters and can match runs without a quantization", () => {
    const runs = [
      makeRun({ id: "a", quantization: "int8" }),
      makeRun({ id: "b" }),
      makeRun({ id: "c", concurrency: 4 }),
    ];
    const ids = (filters: Parameters<typeof applyFilters>[1]) =>
      applyFilters(runs, filters).map((run) => run.id);

    expect(ids({})).toEqual(["a", "b", "c"]);
    expect(ids({ quantization: "INT8" })).toEqual(["a"]);
    expect(ids({ quantization: "Not specified", concurrency: "4" })).toEqual(["c"]);
  });
});

it("sorts concurrency options by number", () => {
  const runs = [16, 2, 1].map((concurrency) => makeRun({ concurrency }));
  expect(distinctValues(runs, "concurrency")).toEqual(["1", "2", "16"]);
});

describe("assignSlots", () => {
  it("keeps a group's color when others are filtered out", () => {
    expect(assignSlots(["a", "b", "c"], ["c"]).get("c")).toBe(3);
  });

  it("gives the slots to visible groups when there are too many", () => {
    const all = Array.from({ length: 12 }, (_, i) => `g${i}`);
    expect(assignSlots(all, ["g11"]).get("g11")).toBe(1);
    expect(assignSlots(all, all).size).toBe(8);
  });
});

describe("trendSeries", () => {
  it("does not join runs with a different concurrency", () => {
    const runs = [
      makeRun({ created_at: "2026-01-02T00:00:00Z", latency_p95_ms: 20 }),
      makeRun({ created_at: "2026-01-01T00:00:00Z", latency_p95_ms: 10 }),
      makeRun({ concurrency: 8, latency_p95_ms: 500 }),
      makeRun({ latency_p95_ms: null }),
    ];

    const series = trendSeries(runs, "model", "latency_p95_ms");

    expect(series.map((s) => s.points.map((p) => p.y))).toEqual([[10, 20], [500]]);
    expect(series.map((s) => s.group)).toEqual(["tiny", "tiny"]);
  });
});

describe("scalingSeries", () => {
  it("uses the median of repeats and skips setups with a single level", () => {
    const runs = [
      makeRun({ throughput_tokens_per_sec: 100 }),
      makeRun({ throughput_tokens_per_sec: 300 }),
      makeRun({ concurrency: 4, throughput_tokens_per_sec: 700 }),
      makeRun({ engine: "other", throughput_tokens_per_sec: 5 }),
    ];

    const [series, ...rest] = scalingSeries(runs, "engine", "throughput_tokens_per_sec");

    expect(rest).toEqual([]);
    expect(series.points.map(({ x, y }) => [x, y])).toEqual([
      [1, 200],
      [4, 700],
    ]);
  });

  it("merges series that share a level into one row", () => {
    const runs = ["a", "b"].flatMap((engine) =>
      [1, 2].map((concurrency) => makeRun({ engine, concurrency }))
    );
    const rows = toRows(scalingSeries(runs, "engine", "latency_p95_ms"));
    expect(rows.map((row) => [row.x, Object.keys(row.points).length])).toEqual([
      [1, 2],
      [2, 2],
    ]);
  });
});

it("orders quantization by precision and leaves out unlabelled runs", () => {
  const runs = [
    makeRun({ quantization: "int4" }),
    makeRun({ quantization: "fp16" }),
    makeRun({ quantization: "int8", throughput_tokens_per_sec: null }),
    makeRun(),
  ];

  const table = quantizationTable(runs, "throughput_tokens_per_sec");

  expect(table.rows.map((row) => row.quantization)).toEqual(["FP16", "INT4"]);
  expect(table.bases).toEqual(["tiny · local"]);
});

it("notes only what a median mixes", () => {
  expect(mixtureNote([makeRun(), makeRun()])).toBeNull();
  expect(mixtureNote([makeRun(), makeRun({ concurrency: 2 })])).toContain(
    "across 2 concurrency levels."
  );
});

it("picks the best measured run in either direction", () => {
  const runs = [
    makeRun({ id: "a", latency_p95_ms: 30 }),
    makeRun({ id: "b", latency_p95_ms: 10 }),
    makeRun({ id: "c", latency_p95_ms: null }),
  ];
  expect(bestRun(runs, "latency_p95_ms", "lower")?.id).toBe("b");
  expect(bestRun(runs, "latency_p95_ms", "higher")?.id).toBe("a");
  expect(bestRun([runs[2]], "latency_p95_ms", "lower")).toBeNull();
});
