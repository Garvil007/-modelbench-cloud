"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LoadTestDetail } from "@/lib/load-test-types";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const SERIES_COLORS = ["#6366f1", "#f97316", "#10b981", "#ec4899", "#0ea5e9"];

interface LoadTestChartsProps {
  /** One or more completed/partial load-test runs to compare, overlaid as separate series. */
  runs: LoadTestDetail[];
}

function runLabel(run: LoadTestDetail, index: number): string {
  return run.load_test.name || `Run ${index + 1}`;
}

/** Builds one row per concurrency level across the union of all runs' levels,
 * so each run contributes its own series without requiring identical level sets. */
function buildMetricSeries(
  runs: LoadTestDetail[],
  metric: (result: NonNullable<LoadTestDetail["levels"][number]["result"]>) => number
) {
  const levels = Array.from(
    new Set(runs.flatMap((run) => run.levels.map((l) => l.concurrency)))
  ).sort((a, b) => a - b);

  return levels.map((concurrency) => {
    const row: Record<string, number | string> = { concurrency };
    runs.forEach((run, index) => {
      const level = run.levels.find((l) => l.concurrency === concurrency);
      if (level?.result) {
        row[runLabel(run, index)] = metric(level.result);
      }
    });
    return row;
  });
}

export function LoadTestCharts({ runs }: LoadTestChartsProps) {
  const runsWithResults = runs.filter((r) => r.levels.some((l) => l.result));
  if (runsWithResults.length === 0) return null;

  const throughputData = buildMetricSeries(runsWithResults, (r) => r.throughput_tokens_per_sec);
  const latencyData = buildMetricSeries(runsWithResults, (r) => r.latency_p95_ms);
  const errorRateData = buildMetricSeries(runsWithResults, (r) => r.error_rate * 100);

  const distributionData = runsWithResults.flatMap((run, index) =>
    run.levels
      .filter((l) => l.result)
      .map((l) => ({
        label: `${runLabel(run, index)} @ ${l.concurrency}`,
        successful: l.result!.successful_requests,
        failed: l.result!.failed_requests,
      }))
  );

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <ChartCard title="Throughput vs. concurrency" subtitle="Output tokens/sec">
        <LineChart data={throughputData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="concurrency" label={{ value: "Concurrency", position: "insideBottom", offset: -5 }} />
          <YAxis />
          <Tooltip />
          <Legend />
          {runsWithResults.map((run, index) => (
            <Line
              key={run.load_test.id}
              type="monotone"
              dataKey={runLabel(run, index)}
              stroke={SERIES_COLORS[index % SERIES_COLORS.length]}
              connectNulls
            />
          ))}
        </LineChart>
      </ChartCard>

      <ChartCard title="Latency vs. concurrency" subtitle="P95 latency (ms)">
        <LineChart data={latencyData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="concurrency" label={{ value: "Concurrency", position: "insideBottom", offset: -5 }} />
          <YAxis />
          <Tooltip />
          <Legend />
          {runsWithResults.map((run, index) => (
            <Line
              key={run.load_test.id}
              type="monotone"
              dataKey={runLabel(run, index)}
              stroke={SERIES_COLORS[index % SERIES_COLORS.length]}
              connectNulls
            />
          ))}
        </LineChart>
      </ChartCard>

      <ChartCard title="Error rate vs. concurrency" subtitle="Percent of requests that failed">
        <LineChart data={errorRateData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="concurrency" label={{ value: "Concurrency", position: "insideBottom", offset: -5 }} />
          <YAxis unit="%" />
          <Tooltip />
          <Legend />
          {runsWithResults.map((run, index) => (
            <Line
              key={run.load_test.id}
              type="monotone"
              dataKey={runLabel(run, index)}
              stroke={SERIES_COLORS[index % SERIES_COLORS.length]}
              connectNulls
            />
          ))}
        </LineChart>
      </ChartCard>

      <ChartCard title="Request distribution" subtitle="Successful vs. failed requests, per level">
        <BarChart data={distributionData}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="label" interval={0} angle={-20} textAnchor="end" height={60} tick={{ fontSize: 11 }} />
          <YAxis />
          <Tooltip />
          <Legend />
          <Bar dataKey="successful" stackId="requests" fill="#10b981" />
          <Bar dataKey="failed" stackId="requests" fill="#ef4444" />
        </BarChart>
      </ChartCard>
    </div>
  );
}

function ChartCard({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactElement;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        <p className="text-xs text-muted-foreground">{subtitle}</p>
      </CardHeader>
      <CardContent>
        <ResponsiveContainer width="100%" height={260}>
          {children}
        </ResponsiveContainer>
      </CardContent>
    </Card>
  );
}
