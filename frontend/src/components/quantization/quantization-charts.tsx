"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";
import { AnalyticsChart, AXIS_PROPS } from "@/components/analytics/chart-parts";
import { METRICS, seriesColor, type MetricKey } from "@/lib/analytics";
import { methodLabel, type QuantizationComparisonRow } from "@/lib/quantization-types";

const BAR_CHART_HEIGHT = 220;

const CHARTS: {
  title: string;
  description: string;
  metric: MetricKey;
  value: (row: QuantizationComparisonRow) => number | null;
}[] = [
  {
    title: "Throughput",
    description: "Output tokens per second. Higher is better.",
    metric: "throughput_tokens_per_sec",
    value: (row) => row.throughput_tokens_per_sec,
  },
  {
    title: "P95 latency",
    description: "Lower is better.",
    metric: "latency_p95_ms",
    value: (row) => row.latency_p95_ms,
  },
  {
    title: "Peak GPU memory",
    description: "Lower is better.",
    metric: "gpu_memory_mb",
    value: (row) => row.peak_gpu_memory_mb,
  },
];

export function QuantizationCharts({ rows }: { rows: QuantizationComparisonRow[] }) {
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      {CHARTS.map(({ title, description, metric, value }) => {
        const data = rows.flatMap((row) => {
          const measured = value(row);
          return measured === null
            ? []
            : [{ method: methodLabel(row.quantization), value: measured }];
        });
        const { format } = METRICS[metric];
        return (
          <AnalyticsChart
            key={metric}
            title={title}
            description={description}
            emptyReason={data.length ? null : "Not measured in this comparison."}
          >
            <ResponsiveContainer width="100%" height={BAR_CHART_HEIGHT}>
              <BarChart data={data} margin={{ top: 20, right: 8, bottom: 0, left: 8 }}>
                <CartesianGrid stroke="var(--border)" vertical={false} />
                <XAxis {...AXIS_PROPS} dataKey="method" />
                <YAxis hide domain={[0, "auto"]} />
                <Bar
                  dataKey="value"
                  fill={seriesColor(1)}
                  radius={[4, 4, 0, 0]}
                  maxBarSize={56}
                  isAnimationActive={false}
                >
                  <LabelList
                    dataKey="value"
                    position="top"
                    fill="var(--foreground)"
                    fontSize={11}
                    // Recharts breaks labels at normal spaces.
                    formatter={(label) => format(Number(label)).replace(" ", "\u00a0")}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </AnalyticsChart>
        );
      })}
    </div>
  );
}
