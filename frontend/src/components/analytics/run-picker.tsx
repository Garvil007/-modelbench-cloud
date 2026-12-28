"use client";

import { useState } from "react";
import { Pager } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import {
  configLabel,
  formatMetric,
  METRICS,
  type MemoryMetric,
  type MetricKey,
} from "@/lib/analytics";
import type { AnalyticsRun } from "@/lib/analytics-types";

const PAGE_SIZE = 10;

export function RunPicker({
  runs,
  selected,
  onChange,
  memoryMetric,
}: {
  /** Runs that match the filters, oldest first. */
  runs: AnalyticsRun[];
  selected: ReadonlySet<string>;
  onChange: (selected: ReadonlySet<string>) => void;
  memoryMetric: MemoryMetric;
}) {
  const [requestedPage, setPage] = useState(0);
  const page = Math.min(requestedPage, Math.max(0, Math.ceil(runs.length / PAGE_SIZE) - 1));
  const visible = [...runs].reverse().slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const chosenHere = runs.filter((run) => selected.has(run.id)).length;
  const hidden = selected.size - chosenHere;
  const metrics: MetricKey[] = [
    "throughput_tokens_per_sec",
    "latency_p95_ms",
    "ttft_p95_ms",
    memoryMetric,
    "error_rate",
  ];

  function toggle(id: string) {
    onChange(
      new Set(selected.has(id) ? [...selected].filter((other) => other !== id) : [...selected, id])
    );
  }

  return (
    <details className="rounded-lg border bg-card">
      <summary className="cursor-pointer px-4 py-3 text-sm font-medium">
        Choose runs to compare
        <span className="ml-2 font-normal text-muted-foreground">
          {selected.size === 0
            ? `Using all ${runs.length} matching runs`
            : `Using ${chosenHere} selected of ${runs.length} matching runs`}
          {hidden > 0 && `, ${hidden} selected hidden by filters`}
        </span>
      </summary>
      <div className="flex flex-col gap-3 border-t p-4">
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr className="border-b text-left text-xs whitespace-nowrap text-muted-foreground">
                <th scope="col" className="py-2 pr-3">
                  <span className="sr-only">Selected</span>
                </th>
                {["Date", "Configuration", "Hardware", "Workload", "Concurrency"].map((name) => (
                  <th key={name} scope="col" className="py-2 pr-4 font-medium">
                    {name}
                  </th>
                ))}
                {metrics.map((metric) => (
                  <th key={metric} scope="col" className="py-2 pr-4 font-medium">
                    {METRICS[metric].label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((run) => {
                const date = new Date(run.created_at).toLocaleString();
                return (
                  <tr key={run.id} className="border-b last:border-0">
                    <td className="py-2 pr-3">
                      <input
                        type="checkbox"
                        className="size-4 accent-primary"
                        aria-label={`Compare ${configLabel(run)}, concurrency ${run.concurrency}, ${date}`}
                        checked={selected.has(run.id)}
                        onChange={() => toggle(run.id)}
                      />
                    </td>
                    <td className="py-2 pr-4 whitespace-nowrap">{date}</td>
                    <td className="py-2 pr-4">{configLabel(run)}</td>
                    <td className="py-2 pr-4">{run.hardware}</td>
                    <td className="py-2 pr-4">{run.workload}</td>
                    <td className="py-2 pr-4">{run.concurrency}</td>
                    {metrics.map((metric) => (
                      <td key={metric} className="py-2 pr-4 whitespace-nowrap">
                        {formatMetric(metric, run[metric])}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Pager page={page} pageSize={PAGE_SIZE} total={runs.length} onChange={setPage} />
          {selected.size > 0 && (
            <Button variant="outline" size="sm" onClick={() => onChange(new Set())}>
              Clear selection
            </Button>
          )}
        </div>
      </div>
    </details>
  );
}
