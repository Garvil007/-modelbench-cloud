"use client";

import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AnalyticsChart,
  AXIS_PROPS,
  CHART_HEIGHT,
  GroupLegend,
  TooltipBox,
} from "@/components/analytics/chart-parts";
import { METRICS, seriesColor, type MetricKey } from "@/lib/analytics";
import type { BenchmarkResult } from "@/lib/benchmark-types";
import type { LoadTestDetail } from "@/lib/load-test-types";

const MIN_RATE_SCALE = 0.1;

interface ChartSpec {
  title: string;
  description: string;
  metric: MetricKey;
  value: (result: BenchmarkResult) => number | null;
}

/** A level without a successful request has no timing or throughput to plot. */
const ifMeasured =
  (key: "throughput_tokens_per_sec" | "latency_p95_ms" | "ttft_p95_ms") =>
  (result: BenchmarkResult) =>
    result.successful_requests > 0 && result[key] > 0 ? result[key] : null;

const CHARTS: ChartSpec[] = [
  {
    title: "Throughput",
    description: "Output tokens per second of all requests together. Higher is better.",
    metric: "throughput_tokens_per_sec",
    value: ifMeasured("throughput_tokens_per_sec"),
  },
  {
    title: "P95 latency",
    description: "Without the time a request waits for a free slot. Lower is better.",
    metric: "latency_p95_ms",
    value: ifMeasured("latency_p95_ms"),
  },
  {
    title: "P95 time to first token",
    description: "Lower is better.",
    metric: "ttft_p95_ms",
    value: ifMeasured("ttft_p95_ms"),
  },
  {
    title: "Error rate",
    description: "Share of requests that failed or timed out.",
    metric: "error_rate",
    value: (result) => result.error_rate,
  },
];

type Row = { concurrency: number; values: Record<string, number | null> };

export function levelRows(runs: LoadTestDetail[], value: ChartSpec["value"]): Row[] {
  const levels = [
    ...new Set(runs.flatMap((run) => run.levels.map((level) => level.concurrency))),
  ].sort((a, b) => a - b);
  return levels.map((concurrency) => ({
    concurrency,
    values: Object.fromEntries(
      runs.map((run) => {
        const result = run.levels.find(
          (level) => level.concurrency === concurrency
        )?.result;
        return [run.load_test.id, result ? value(result) : null];
      })
    ),
  }));
}

export function runLabel(run: LoadTestDetail["load_test"]): string {
  return run.name || `Run ${run.id.slice(0, 8)}`;
}

export function LoadTestCharts({ runs }: { runs: LoadTestDetail[] }) {
  // The ID keeps two runs with the same name apart.
  const slots = new Map(runs.map((run, index) => [run.load_test.id, index + 1]));
  const names = new Map(
    runs.map((run) => [run.load_test.id, runLabel(run.load_test)] as const)
  );
  const legendSlots = new Map(
    runs.map((run, index) => [
      `${names.get(run.load_test.id)}${duplicateSuffix(runs, index)}`,
      index + 1,
    ])
  );

  return (
    <div className="flex flex-col gap-4">
      <GroupLegend groups={[...legendSlots.keys()]} slots={legendSlots} />
      <div className="grid gap-4 lg:grid-cols-2">
        {CHARTS.map((chart) => (
          <LevelChart
            key={chart.metric}
            chart={chart}
            rows={levelRows(runs, chart.value)}
            slots={slots}
            names={names}
          />
        ))}
      </div>
    </div>
  );
}

function duplicateSuffix(runs: LoadTestDetail[], index: number): string {
  const name = runs[index].load_test.name;
  const isRepeated = runs.filter((run) => run.load_test.name === name).length > 1;
  return name && isRepeated ? ` (${runs[index].load_test.id.slice(0, 8)})` : "";
}

function LevelChart({
  chart,
  rows,
  slots,
  names,
}: {
  chart: ChartSpec;
  rows: Row[];
  slots: Map<string, number>;
  names: Map<string, string>;
}) {
  const hasValues = rows.some((row) =>
    Object.values(row.values).some((value) => value !== null)
  );
  const { format } = METRICS[chart.metric];
  const isRate = chart.metric === "error_rate";
  return (
    <AnalyticsChart
      title={chart.title}
      description={chart.description}
      emptyReason={hasValues ? null : "No request of these runs succeeded."}
    >
      <ResponsiveContainer width="100%" height={CHART_HEIGHT}>
        <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 16, left: 4 }}>
          <CartesianGrid stroke="var(--border)" vertical={false} />
          <XAxis
            {...AXIS_PROPS}
            dataKey="concurrency"
            label={{
              value: "Concurrency",
              position: "insideBottom",
              offset: -10,
              fill: "var(--muted-foreground)",
              fontSize: 12,
            }}
          />
          <YAxis
            {...AXIS_PROPS}
            axisLine={false}
            width={76}
            // Without this, a chart of zeros gets a scale far above 100%.
            domain={[0, isRate ? (max: number) => Math.max(max, MIN_RATE_SCALE) : "auto"]}
            tickFormatter={format}
          />
          <Tooltip
            cursor={{ stroke: "var(--muted-foreground)" }}
            content={({ active, payload }) => {
              const row = payload?.[0]?.payload as Row | undefined;
              if (!active || !row) return null;
              return (
                <TooltipBox
                  title={`Concurrency ${row.concurrency}`}
                  rows={Object.entries(row.values).flatMap(([id, value]) =>
                    value === null
                      ? []
                      : [
                          {
                            key: id,
                            color: seriesColor(slots.get(id)),
                            value: format(value),
                            label: names.get(id) ?? "",
                          },
                        ]
                  )}
                />
              );
            }}
          />
          {[...slots].map(([id, slot]) => (
            <Line
              key={id}
              dataKey={(row: Row) => row.values[id]}
              name={names.get(id)}
              stroke={seriesColor(slot)}
              strokeWidth={2}
              dot={{
                r: 4,
                fill: seriesColor(slot),
                stroke: "var(--card)",
                strokeWidth: 2,
              }}
              connectNulls
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </AnalyticsChart>
  );
}
