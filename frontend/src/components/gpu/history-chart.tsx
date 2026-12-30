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
  TooltipBox,
} from "@/components/analytics/chart-parts";
import { seriesColor } from "@/lib/analytics";
import type { GpuMonitoringSample } from "@/lib/gpu-types";

const HISTORY_CHART_HEIGHT = 220;

export function HistoryChart({
  title,
  samples,
  value,
  format,
  max,
}: {
  title: string;
  samples: GpuMonitoringSample[];
  value: (sample: GpuMonitoringSample) => number | null;
  format: (value: number) => string;
  max?: number;
}) {
  const points = samples.map((sample) => ({
    time: new Date(sample.recorded_at).getTime(),
    value: value(sample),
  }));
  const isEmpty = points.every((point) => point.value === null);
  return (
    <AnalyticsChart
      title={title}
      description="One reading every few seconds."
      emptyReason={isEmpty ? "The GPU does not report this value." : null}
    >
      <ResponsiveContainer width="100%" height={HISTORY_CHART_HEIGHT}>
        <LineChart data={points} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
          <CartesianGrid stroke="var(--border)" vertical={false} />
          <XAxis
            {...AXIS_PROPS}
            dataKey="time"
            type="number"
            scale="time"
            domain={["dataMin", "dataMax"]}
            minTickGap={40}
            tickFormatter={(time: number) =>
              new Date(time).toLocaleTimeString(undefined, {
                hour: "2-digit",
                minute: "2-digit",
              })
            }
          />
          <YAxis
            {...AXIS_PROPS}
            axisLine={false}
            width={64}
            domain={[0, max ?? "auto"]}
            tickFormatter={format}
          />
          <Tooltip
            cursor={{ stroke: "var(--muted-foreground)" }}
            content={({ active, payload }) => {
              const point = payload?.[0]?.payload as (typeof points)[number] | undefined;
              if (!active || !point || point.value === null) return null;
              return (
                <TooltipBox
                  title={new Date(point.time).toLocaleTimeString()}
                  rows={[
                    {
                      key: "value",
                      color: seriesColor(1),
                      value: format(point.value),
                      label: "",
                    },
                  ]}
                />
              );
            }}
          />
          <Line
            dataKey="value"
            stroke={seriesColor(1)}
            strokeWidth={2}
            dot={points.length === 1}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </AnalyticsChart>
  );
}
