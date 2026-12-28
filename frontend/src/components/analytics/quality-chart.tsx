"use client";

import { useState } from "react";
import {
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import {
  AnalyticsChart,
  AXIS_PROPS,
  GroupLegend,
  seriesShape,
  TooltipBox,
} from "@/components/analytics/chart-parts";
import type { ChartScope } from "@/components/analytics/line-charts";
import { Field, Select } from "@/components/evaluation/shared";
import {
  configLabel,
  dimensionValue,
  formatMetric,
  formatTick,
  qualitySources,
  seriesColor,
} from "@/lib/analytics";
import type { AnalyticsRun, GroupBy, QualityScore } from "@/lib/analytics-types";

const HEIGHT = 380;
const MAX_LABELLED_POINTS = 8;

interface QualityPoint {
  throughput: number;
  quality: number;
  label: string;
  /** Drawn beside the point, so only what the legend does not already say. */
  shortLabel: string;
  run: AnalyticsRun;
  score: QualityScore;
}

function shortLabel(run: AnalyticsRun, groupBy: GroupBy): string {
  const text =
    groupBy === "quantization" ? run.model : (run.quantization?.toUpperCase() ?? run.engine);
  // Non-breaking, because Recharts wraps labels at spaces.
  return text.replaceAll(" ", "\u00a0");
}

const formatScore = (value: number) => `${value.toFixed(0)}%`;

export function QualityChart({ runs, groupBy, slots }: ChartScope) {
  const [chosen, setChosen] = useState("");
  const sources = qualitySources(runs);
  const source = sources.find(({ key }) => key === chosen) ?? sources[0];
  const points: QualityPoint[] = runs.flatMap((run) => {
    const score = run.quality.find((q) => q.source_key === source?.key);
    return score && run.throughput_tokens_per_sec != null
      ? [
          {
            throughput: run.throughput_tokens_per_sec,
            quality: score.score * 100,
            label: configLabel(run),
            shortLabel: shortLabel(run, groupBy),
            run,
            score,
          },
        ]
      : [];
  });
  const groups = [...Map.groupBy(points, ({ run }) => dimensionValue(run, groupBy))];

  return (
    <div className="flex flex-col gap-4">
      <GroupLegend groups={groups.map(([group]) => group)} slots={slots} withShapes />
      {sources.length > 0 && (
        <div className="max-w-xs">
          <Field label="Quality measured by" htmlFor="quality-source">
            <Select
              id="quality-source"
              value={source.key}
              onChange={(event) => setChosen(event.target.value)}
            >
              {sources.map(({ key, label }) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </Select>
          </Field>
        </div>
      )}
      <AnalyticsChart
        title="Quality versus throughput"
        description="Up and to the right is better. Each point is one benchmark run."
        emptyReason={
          points.length
            ? null
            : "Run a quantization comparison, or a quality evaluation with the same model, engine and quantization as a benchmark."
        }
      >
        <ResponsiveContainer width="100%" height={HEIGHT}>
          <ScatterChart margin={{ top: 24, right: 32, bottom: 24, left: 4 }}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis
              {...AXIS_PROPS}
              type="number"
              dataKey="throughput"
              domain={[0, "auto"]}
              tickFormatter={formatTick("throughput_tokens_per_sec")}
              label={{
                value: "Output tokens per second",
                position: "insideBottom",
                offset: -12,
                fill: "var(--muted-foreground)",
                fontSize: 12,
              }}
            />
            <YAxis
              {...AXIS_PROPS}
              type="number"
              dataKey="quality"
              domain={[0, 100]}
              width={56}
              tickFormatter={formatScore}
            />
            <ZAxis range={[110, 110]} />
            <Tooltip
              cursor={false}
              content={({ active, payload }) => {
                const point = payload?.[0]?.payload as QualityPoint | undefined;
                if (!active || !point) return null;
                const color = seriesColor(slots.get(dimensionValue(point.run, groupBy)));
                return (
                  <TooltipBox
                    title={`${point.label}, concurrency ${point.run.concurrency}`}
                    rows={[
                      {
                        key: "quality",
                        color,
                        value: formatScore(point.quality),
                        label: `passed, from ${point.score.examples} prompts`,
                      },
                      {
                        key: "throughput",
                        color,
                        value: formatMetric("throughput_tokens_per_sec", point.throughput),
                        label: "throughput",
                      },
                    ]}
                  />
                );
              }}
            />
            {groups.map(([group, members]) => {
              const slot = slots.get(group);
              return (
                <Scatter
                  key={group}
                  name={group}
                  data={members}
                  fill={seriesColor(slot)}
                  shape={seriesShape(slot)}
                  isAnimationActive={false}
                >
                  {points.length <= MAX_LABELLED_POINTS && (
                    <LabelList
                      dataKey="shortLabel"
                      position="top"
                      style={{ fill: "var(--foreground)", fontSize: 11 }}
                    />
                  )}
                </Scatter>
              );
            })}
          </ScatterChart>
        </ResponsiveContainer>
      </AnalyticsChart>
      <p className="text-xs text-muted-foreground">
        The quantization quick check looks for expected keywords in a handful of answers, so small
        differences mean little. Evaluation datasets use the latest pass rate of exact-match and
        structure checks for the same model, engine and quantization, measured in a separate run.
        Scores from different sources are not comparable.
      </p>
    </div>
  );
}
