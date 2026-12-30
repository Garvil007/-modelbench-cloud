import { describe, expect, it } from "vitest";
import type { BenchmarkResult } from "@/lib/benchmark-types";
import type { LoadTestDetail } from "@/lib/load-test-types";
import { levelRows } from "./load-test-charts";

function run(id: string, levels: Record<number, number | null>): LoadTestDetail {
  return {
    load_test: { id, name: "same name" },
    levels: Object.entries(levels).map(([concurrency, error_rate]) => ({
      concurrency: Number(concurrency),
      result: error_rate === null ? null : ({ error_rate } as BenchmarkResult),
    })),
  } as LoadTestDetail;
}

describe("levelRows", () => {
  it("keeps runs with the same name apart and leaves gaps for missing levels", () => {
    const rows = levelRows(
      [run("a", { 1: 0, 4: 0.5 }), run("b", { 2: 0.1, 4: null })],
      (result) => result.error_rate
    );

    expect(rows).toEqual([
      { concurrency: 1, values: { a: 0, b: null } },
      { concurrency: 2, values: { a: null, b: 0.1 } },
      { concurrency: 4, values: { a: 0.5, b: null } },
    ]);
  });
});
