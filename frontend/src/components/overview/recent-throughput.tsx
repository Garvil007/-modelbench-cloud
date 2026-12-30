import { LineChart } from "lucide-react";
import { EmptyState } from "@/components/data-display/empty-state";
import { DemoBadge } from "@/components/reports/demo-badge";
import { configLabel, formatMetric, seriesColor } from "@/lib/analytics";
import type { AnalyticsRun } from "@/lib/analytics-types";

const SHOWN_RUNS = 6;

export function RecentThroughput({ runs }: { runs: AnalyticsRun[] }) {
  // The API sends the oldest run first.
  const shown = runs
    .filter((run) => run.throughput_tokens_per_sec !== null)
    .slice(-SHOWN_RUNS)
    .reverse();
  if (shown.length === 0) {
    return (
      <EmptyState
        icon={LineChart}
        title="No measurements yet"
        description="The throughput of completed runs appears here."
      />
    );
  }
  const highest = Math.max(...shown.map((run) => run.throughput_tokens_per_sec ?? 0));
  return (
    <ul className="flex flex-col gap-3">
      {shown.map((run) => (
        <li key={run.id} className="flex flex-col gap-1">
          <div className="flex items-baseline justify-between gap-4 text-sm">
            <span className="flex min-w-0 flex-wrap items-center gap-x-2">
              <span className="font-medium">{configLabel(run)}</span>
              {run.is_demo && <DemoBadge />}
              <span className="text-xs text-muted-foreground">
                {run.workload}, concurrency {run.concurrency}
              </span>
            </span>
            <span className="font-medium whitespace-nowrap tabular-nums">
              {formatMetric("throughput_tokens_per_sec", run.throughput_tokens_per_sec)}
            </span>
          </div>
          <div aria-hidden className="h-2 rounded-full bg-muted">
            <div
              className="h-2 rounded-full"
              style={{
                width: `${highest ? ((run.throughput_tokens_per_sec ?? 0) / highest) * 100 : 0}%`,
                background: seriesColor(1),
              }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}
