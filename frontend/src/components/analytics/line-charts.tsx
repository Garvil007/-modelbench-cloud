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
  TooltipBox,
} from "@/components/analytics/chart-parts";
import {
  configLabel,
  formatTick,
  METRICS,
  scalingSeries,
  seriesColor,
  toRows,
  trendSeries,
  type ChartRow,
  type MemoryMetric,
  type MetricKey,
  type Series,
} from "@/lib/analytics";
import type { AnalyticsRun, GroupBy } from "@/lib/analytics-types";

const DAY_MS = 86_400_000;

export interface ChartScope {
  runs: AnalyticsRun[];
  groupBy: GroupBy;
  slots: Map<string, number>;
}

function pointLabel(run: AnalyticsRun, runCount: number, isTrend: boolean): string {
  const parts = [configLabel(run), run.workload];
  if (isTrend) parts.push(`concurrency ${run.concurrency}`);
  if (runCount > 1) parts.push(`median of ${runCount} runs`);
  return parts.join(", ");
}

function MetricLines({
  series,
  metric,
  slots,
  kind,
}: {
  series: Series[];
  metric: MetricKey;
  slots: Map<string, number>;
  kind: "trend" | "scaling";
}) {
  const isTrend = kind === "trend";
  const rows = toRows(series);
  const xs = rows.map((row) => row.x);
  const span = Math.max(...xs) - Math.min(...xs);
  const formatTime = (x: number) =>
    new Date(x).toLocaleString(
      undefined,
      span > 2 * DAY_MS
        ? { month: "short", day: "numeric" }
        : { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }
    );
  const colorOf = new Map(series.map((s) => [s.id, seriesColor(slots.get(s.group))]));

  return (
    <ResponsiveContainer width="100%" height={CHART_HEIGHT}>
      <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
        <CartesianGrid stroke="var(--border)" vertical={false} />
        {isTrend ? (
          <XAxis
            {...AXIS_PROPS}
            dataKey="x"
            type="number"
            scale="time"
            domain={span ? ["dataMin", "dataMax"] : [xs[0] - DAY_MS / 24, xs[0] + DAY_MS / 24]}
            tickFormatter={formatTime}
            minTickGap={32}
          />
        ) : (
          <XAxis {...AXIS_PROPS} dataKey="x" />
        )}
        <YAxis
          {...AXIS_PROPS}
          axisLine={false}
          width={72}
          domain={[0, "auto"]}
          tickFormatter={formatTick(metric)}
        />
        <Tooltip
          cursor={{ stroke: "var(--muted-foreground)" }}
          content={({ active, payload }) => {
            const row = payload?.[0]?.payload as ChartRow | undefined;
            if (!active || !row) return null;
            return (
              <TooltipBox
                title={
                  isTrend ? new Date(row.x).toLocaleString() : `Concurrency ${row.x}`
                }
                rows={Object.entries(row.points).map(([id, point]) => ({
                  key: id,
                  color: colorOf.get(id) ?? seriesColor(undefined),
                  value: METRICS[metric].format(point.y),
                  label: pointLabel(point.runs[0], point.runs.length, isTrend),
                }))}
              />
            );
          }}
        />
        {series.map((s) => (
          <Line
            key={s.id}
            dataKey={(row: ChartRow) => row.points[s.id]?.y}
            name={s.id}
            stroke={colorOf.get(s.id)}
            strokeWidth={2}
            dot={{ r: 4, fill: colorOf.get(s.id), stroke: "var(--card)", strokeWidth: 2 }}
            activeDot={{ r: 6 }}
            connectNulls
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

const MEMORY_EMPTY: Record<MemoryMetric, string> = {
  gpu_memory_percent:
    "No GPU memory samples for these runs. They need the worker's GPU monitoring to be running during a benchmark.",
  gpu_memory_mb: "No GPU memory was recorded for these runs, for example because they ran on the CPU.",
  process_memory_mb: "Process memory is only recorded for engines that run inside the worker.",
};

export function TrendCharts({
  runs,
  groupBy,
  slots,
  memoryMetric,
}: ChartScope & { memoryMetric: MemoryMetric }) {
  const charts: { metric: MetricKey; title: string; description: string; empty: string }[] = [
    {
      metric: "ttft_p95_ms",
      title: "TTFT trend",
      description: "95th percentile time to first token, excluding queue wait",
      empty: "No run in this selection recorded a first token.",
    },
    {
      metric: "latency_p95_ms",
      title: "P95 latency trend",
      description: "95% of successful requests finished within this time",
      empty: "No run in this selection has a successful request.",
    },
    {
      metric: "throughput_tokens_per_sec",
      title: "Throughput trend",
      description: "Output tokens per second across all parallel requests",
      empty: "No run in this selection has a successful request.",
    },
    {
      metric: memoryMetric,
      title: "Memory trend",
      description: METRICS[memoryMetric].label,
      empty: MEMORY_EMPTY[memoryMetric],
    },
  ];
  return (
    <div className="flex flex-col gap-3">
      <p className="text-xs text-muted-foreground">
        Each dot is one run. A line joins runs only when everything matches: model, engine,
        quantization, hardware, workload and concurrency.
      </p>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {charts.map(({ metric, title, description, empty }) => {
          const series = trendSeries(runs, groupBy, metric);
          return (
            <AnalyticsChart
              key={title}
              title={title}
              description={description}
              emptyReason={series.length ? null : empty}
            >
              <MetricLines series={series} metric={metric} slots={slots} kind="trend" />
            </AnalyticsChart>
          );
        })}
      </div>
    </div>
  );
}

const SCALING_CHARTS: { metric: MetricKey; title: string; description: string }[] = [
  {
    metric: "throughput_tokens_per_sec",
    title: "Throughput by concurrency",
    description: "Output tokens per second. A flat line means more load adds no output",
  },
  {
    metric: "latency_p95_ms",
    title: "P95 latency by concurrency",
    description: "How much slower requests get as load rises",
  },
  {
    metric: "ttft_p95_ms",
    title: "TTFT P95 by concurrency",
    description: "A steep rise suggests queueing inside the engine",
  },
  {
    metric: "error_rate",
    title: "Error rate by concurrency",
    description: "Share of requests that failed",
  },
];

export function ScalingCharts({ runs, groupBy, slots }: ChartScope) {
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      {SCALING_CHARTS.map(({ metric, title, description }) => {
        const series = scalingSeries(runs, groupBy, metric);
        return (
          <AnalyticsChart
            key={metric}
            title={title}
            description={description}
            emptyReason={
              series.length
                ? null
                : "Needs one setup and workload measured at two or more concurrency levels. Run a load test to get them."
            }
          >
            <MetricLines series={series} metric={metric} slots={slots} kind="scaling" />
          </AnalyticsChart>
        );
      })}
    </div>
  );
}
