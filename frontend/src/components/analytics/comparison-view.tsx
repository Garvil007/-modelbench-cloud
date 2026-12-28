"use client";

import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AnalyticsChart, AXIS_PROPS, TooltipBox } from "@/components/analytics/chart-parts";
import { ChartCard } from "@/components/data-display/chart-card";
import { Field, Select } from "@/components/evaluation/shared";
import {
  formatMetric,
  formatTick,
  GROUP_LABELS,
  METRICS,
  seriesColor,
  type MemoryMetric,
  type MetricKey,
} from "@/lib/analytics";
import type { ComparisonGroup, ComparisonResult, MetricStat } from "@/lib/analytics-types";

const ROW_HEIGHT = 44;
const AXIS_HEIGHT = 40;
const MAX_LABEL_LENGTH = 24;

interface BarRow {
  key: string;
  value: number;
  stat: MetricStat;
  fill: string;
}

function shorten(label: string): string {
  return label.length > MAX_LABEL_LENGTH ? `${label.slice(0, MAX_LABEL_LENGTH - 1)}…` : label;
}

function GroupBars({
  groups,
  metric,
  slots,
}: {
  groups: ComparisonGroup[];
  metric: MetricKey;
  slots: Map<string, number>;
}) {
  const rows: BarRow[] = groups.flatMap((group) => {
    const stat = group.metrics[metric];
    return stat
      ? [{ key: group.key, value: stat.median, stat, fill: seriesColor(slots.get(group.key)) }]
      : [];
  });
  return (
    <ResponsiveContainer width="100%" height={rows.length * ROW_HEIGHT + AXIS_HEIGHT}>
      <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 72, bottom: 4, left: 4 }}>
        <CartesianGrid stroke="var(--border)" horizontal={false} />
        <XAxis
          {...AXIS_PROPS}
          type="number"
          domain={[0, "auto"]}
          tickFormatter={formatTick(metric)}
          minTickGap={24}
        />
        <YAxis
          {...AXIS_PROPS}
          type="category"
          dataKey="key"
          width={168}
          tickFormatter={shorten}
        />
        <Tooltip
          cursor={{ fill: "var(--muted)" }}
          content={({ active, payload }) => {
            const row = payload?.[0]?.payload as BarRow | undefined;
            if (!active || !row) return null;
            const range = `${formatMetric(metric, row.stat.min)} to ${formatMetric(metric, row.stat.max)}`;
            return (
              <TooltipBox
                title={row.key}
                rows={[
                  {
                    key: "median",
                    color: row.fill,
                    value: formatMetric(metric, row.value),
                    label:
                      row.stat.runs > 1
                        ? `median of ${row.stat.runs} runs, range ${range}`
                        : "from 1 run",
                  },
                ]}
              />
            );
          }}
        />
        <Bar dataKey="value" barSize={20} radius={[0, 4, 4, 0]} isAnimationActive={false}>
          <LabelList
            dataKey="value"
            position="right"
            formatter={(value) => formatMetric(metric, Number(value))}
            style={{ fill: "var(--foreground)", fontSize: 12 }}
          />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

function percentChange(stat: MetricStat | null, base: MetricStat | null | undefined): string {
  if (!stat || !base || base.median === 0) return "";
  const change = ((stat.median - base.median) / base.median) * 100;
  return `${change > 0 ? "+" : ""}${change.toFixed(1)}%`;
}

function ComparisonTable({
  result,
  metrics,
}: {
  result: ComparisonResult;
  metrics: MetricKey[];
}) {
  const [chosen, setChosen] = useState("");
  const baseline = result.groups.find((group) => group.key === chosen) ?? result.groups[0];
  return (
    <ChartCard
      title="Side by side"
      description="Median across each group's runs, with the change from the baseline"
      action={
        <Field label="Baseline" htmlFor="comparison-baseline">
          <Select
            id="comparison-baseline"
            value={baseline.key}
            onChange={(event) => setChosen(event.target.value)}
          >
            {result.groups.map((group) => (
              <option key={group.key} value={group.key}>
                {group.key}
              </option>
            ))}
          </Select>
        </Field>
      }
    >
      <div className="overflow-x-auto">
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr className="border-b text-left text-xs text-muted-foreground">
              <th scope="col" className="py-2 pr-4 font-medium">
                {GROUP_LABELS[result.group_by]}
              </th>
              <th scope="col" className="py-2 pr-4 font-medium">
                Runs
              </th>
              {metrics.map((metric) => (
                <th key={metric} scope="col" className="py-2 pr-4 font-medium">
                  {METRICS[metric].label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {result.groups.map((group) => (
              <tr key={group.key} className="border-b last:border-0">
                <th scope="row" className="py-2 pr-4 text-left font-medium">
                  {group.key}
                  {group === baseline && (
                    <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                      baseline
                    </span>
                  )}
                </th>
                <td className="py-2 pr-4">{group.run_count}</td>
                {metrics.map((metric) => (
                  <td key={metric} className="py-2 pr-4 whitespace-nowrap">
                    {formatMetric(metric, group.metrics[metric]?.median)}{" "}
                    {group !== baseline && (
                      <span className="text-xs text-muted-foreground">
                        {percentChange(group.metrics[metric], baseline.metrics[metric])}
                      </span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </ChartCard>
  );
}

export function ComparisonView({
  result,
  slots,
  memoryMetric,
}: {
  result: ComparisonResult;
  slots: Map<string, number>;
  memoryMetric: MemoryMetric;
}) {
  const charts: { metric: MetricKey; title: string; description: string }[] = [
    {
      metric: "throughput_tokens_per_sec",
      title: "Throughput comparison",
      description: "Output tokens per second, higher is better",
    },
    {
      metric: memoryMetric,
      title: "Memory utilization",
      description: METRICS[memoryMetric].label,
    },
    {
      metric: "latency_p95_ms",
      title: "P95 latency comparison",
      description: "Lower is better",
    },
    { metric: "ttft_p95_ms", title: "TTFT P95 comparison", description: "Lower is better" },
  ];
  return (
    <div className="flex flex-col gap-4">
      {result.warnings.map((warning) => (
        <p key={warning} role="note" className="rounded-lg border bg-muted/50 p-3 text-sm">
          {warning}
        </p>
      ))}
      <ComparisonTable
        result={result}
        metrics={[...charts.map((chart) => chart.metric), "error_rate"]}
      />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {charts.map(({ metric, title, description }) => (
          <AnalyticsChart
            key={title}
            title={title}
            description={description}
            emptyReason={
              result.groups.some((group) => group.metrics[metric])
                ? null
                : "This was not measured in any of these runs."
            }
          >
            <GroupBars groups={result.groups} metric={metric} slots={slots} />
          </AnalyticsChart>
        ))}
      </div>
    </div>
  );
}
