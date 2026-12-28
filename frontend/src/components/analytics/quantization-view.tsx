"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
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
import {
  assignSlots,
  formatTick,
  METRICS,
  mixtureNote,
  quantizationTable,
  seriesColor,
  type MemoryMetric,
  type MetricKey,
  type QuantizationTable,
} from "@/lib/analytics";
import type { AnalyticsRun } from "@/lib/analytics-types";

type Row = QuantizationTable["rows"][number];

function QuantizationBars({
  table,
  metric,
  slots,
}: {
  table: QuantizationTable;
  metric: MetricKey;
  slots: Map<string, number>;
}) {
  const colorOf = (base: string) => seriesColor(slots.get(base));
  return (
    <ResponsiveContainer width="100%" height={CHART_HEIGHT}>
      <BarChart data={table.rows} barGap={2} margin={{ top: 8, right: 8, bottom: 4, left: 4 }}>
        <CartesianGrid stroke="var(--border)" vertical={false} />
        <XAxis {...AXIS_PROPS} dataKey="quantization" />
        <YAxis
          {...AXIS_PROPS}
          axisLine={false}
          width={72}
          tickFormatter={formatTick(metric)}
        />
        <Tooltip
          cursor={{ fill: "var(--muted)" }}
          content={({ active, payload }) => {
            const row = payload?.[0]?.payload as Row | undefined;
            if (!active || !row) return null;
            return (
              <TooltipBox
                title={row.quantization}
                rows={Object.entries(row.values).map(([base, value]) => ({
                  key: base,
                  color: colorOf(base),
                  value: METRICS[metric].format(value),
                  label: base,
                }))}
              />
            );
          }}
        />
        {table.bases.map((base) => (
          <Bar
            key={base}
            dataKey={(row: Row) => row.values[base]}
            name={base}
            fill={colorOf(base)}
            maxBarSize={32}
            radius={[4, 4, 0, 0]}
            isAnimationActive={false}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function QuantizationView({
  runs,
  memoryMetric,
}: {
  runs: AnalyticsRun[];
  memoryMetric: MemoryMetric;
}) {
  const labelled = runs.filter((run) => run.quantization);
  const bases = [...new Set(labelled.map((run) => `${run.model} · ${run.engine}`))].sort();
  const slots = assignSlots(bases, bases);
  const note = mixtureNote(labelled);
  const charts: { metric: MetricKey; description: string }[] = [
    { metric: "throughput_tokens_per_sec", description: "Output tokens per second, higher is better" },
    { metric: "latency_p95_ms", description: "Lower is better" },
    { metric: "ttft_p95_ms", description: "Lower is better" },
    { metric: memoryMetric, description: "Lower leaves more room for context and batching" },
  ];
  return (
    <div className="flex flex-col gap-4">
      <GroupLegend groups={bases} slots={slots} />
      {note && <p className="text-xs text-muted-foreground">{note}</p>}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {charts.map(({ metric, description }) => {
          const table = quantizationTable(runs, metric);
          return (
            <AnalyticsChart
              key={metric}
              title={`${METRICS[metric].label} by quantization`}
              description={description}
              emptyReason={
                table.rows.length
                  ? null
                  : "No run in this selection has both a recorded quantization and this measurement."
              }
            >
              <QuantizationBars table={table} metric={metric} slots={slots} />
            </AnalyticsChart>
          );
        })}
      </div>
    </div>
  );
}
