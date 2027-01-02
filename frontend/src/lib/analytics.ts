import type { AnalyticsRun, GroupBy } from "@/lib/analytics-types";

export const GROUP_LABELS: Record<GroupBy, string> = {
  model: "Model",
  engine: "Inference engine",
  quantization: "Quantization",
  hardware: "Hardware",
  workload: "Workload",
};
export const GROUP_KEYS = Object.keys(GROUP_LABELS) as GroupBy[];

export type FilterKey = GroupBy | "concurrency";
export const FILTER_LABELS: Record<FilterKey, string> = {
  ...GROUP_LABELS,
  concurrency: "Concurrency",
};
export const FILTER_KEYS = Object.keys(FILTER_LABELS) as FilterKey[];
/** Chosen value per dimension. A missing key means "all". */
export type Filters = Partial<Record<FilterKey, string>>;

/** Must match UNSPECIFIED in the backend's performance_comparison.py. */
export const UNSPECIFIED = "Not specified";
/** Must match STANDARD_DECODING in the backend's schemas/analytics.py. */
const STANDARD_DECODING = "Standard";
export const SERIES_SLOTS = 8;

const PRECISION_ORDER = [
  "FP32",
  "BF16",
  "FP16",
  "INT8",
  "Q8_0",
  "Q6_K",
  "Q5_K_M",
  "INT4",
  "AWQ",
  "GPTQ",
  "Q4_K_M",
  "Q3_K_M",
  "Q2_K",
];

export type MetricKey =
  | "throughput_tokens_per_sec"
  | "latency_p95_ms"
  | "ttft_p95_ms"
  | "error_rate"
  | "gpu_memory_percent"
  | "gpu_memory_mb"
  | "process_memory_mb";
export type MemoryMetric = Extract<
  MetricKey,
  "gpu_memory_percent" | "gpu_memory_mb" | "process_memory_mb"
>;

const formatMs = (value: number) =>
  value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(0)} ms`;
const formatMemory = (value: number) =>
  value >= 1024 ? `${(value / 1024).toFixed(1)} GB` : `${value.toFixed(0)} MB`;

export const METRICS: Record<
  MetricKey,
  { label: string; format: (value: number) => string }
> = {
  throughput_tokens_per_sec: {
    label: "Throughput",
    format: (value) => `${value.toFixed(value < 10 ? 1 : 0)} tok/s`,
  },
  latency_p95_ms: { label: "P95 latency", format: formatMs },
  ttft_p95_ms: { label: "TTFT P95", format: formatMs },
  error_rate: { label: "Error rate", format: (value) => `${(value * 100).toFixed(1)}%` },
  gpu_memory_percent: {
    label: "Peak GPU memory used",
    format: (value) => `${value.toFixed(0)}%`,
  },
  gpu_memory_mb: { label: "Peak GPU memory", format: formatMemory },
  process_memory_mb: { label: "Process memory", format: formatMemory },
};

export const MEMORY_METRICS: Record<MemoryMetric, string> = {
  gpu_memory_percent: "GPU memory, % of device",
  gpu_memory_mb: "GPU memory, size",
  process_memory_mb: "Process RAM (local engines)",
};

/** Axis ticks: throughput drops its unit, which would wrap onto a second line. */
export function formatTick(metric: MetricKey): (value: number) => string {
  return metric === "throughput_tokens_per_sec"
    ? (value) => value.toLocaleString()
    : METRICS[metric].format;
}

export function formatMetric(
  metric: MetricKey,
  value: number | null | undefined
): string {
  return value == null ? "—" : METRICS[metric].format(value);
}

export function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export function dimensionValue(run: AnalyticsRun, key: FilterKey): string {
  if (key === "quantization") return run.quantization?.toUpperCase() ?? UNSPECIFIED;
  return String(run[key]);
}

/** Empty for a standard run. */
function speculativeLabel(run: AnalyticsRun): string[] {
  return run.decoding && run.decoding !== STANDARD_DECODING ? [run.decoding] : [];
}

export function configLabel(run: AnalyticsRun): string {
  return [
    run.model,
    run.engine,
    ...(run.quantization ? [run.quantization.toUpperCase()] : []),
    ...speculativeLabel(run),
  ].join(" · ");
}

export function applyFilters(runs: AnalyticsRun[], filters: Filters): AnalyticsRun[] {
  return runs.filter((run) =>
    FILTER_KEYS.every((key) => !filters[key] || dimensionValue(run, key) === filters[key])
  );
}

export function distinctValues(runs: AnalyticsRun[], key: FilterKey): string[] {
  return [...new Set(runs.map((run) => dimensionValue(run, key)))].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true })
  );
}

/**
 * Color slot (1-8) per group. Slots come from every loaded group, so filtering
 * never recolors the ones that stay. With more groups than slots, the visible
 * groups get the slots and the rest are left out of the map (drawn gray).
 */
export function assignSlots(all: string[], visible: string[]): Map<string, number> {
  const keys = all.length <= SERIES_SLOTS ? all : visible;
  return new Map(keys.slice(0, SERIES_SLOTS).map((key, index) => [key, index + 1]));
}

export function seriesColor(slot: number | undefined): string {
  return slot ? `var(--series-${slot})` : "var(--muted-foreground)";
}

export interface SeriesPoint {
  x: number;
  y: number;
  runs: AnalyticsRun[];
}

export interface Series {
  id: string;
  group: string;
  points: SeriesPoint[];
}

function buildSeries(
  runs: AnalyticsRun[],
  groupBy: GroupBy,
  metric: MetricKey,
  matchOn: FilterKey[],
  xOf: (run: AnalyticsRun) => number
): Series[] {
  const byConfig = Map.groupBy(
    runs.filter((run) => run[metric] != null),
    (run) =>
      JSON.stringify([
        ...matchOn.map((key) => dimensionValue(run, key)),
        run.decoding ?? STANDARD_DECODING,
      ])
  );
  return [...byConfig].map(([id, members]) => ({
    id,
    group: dimensionValue(members[0], groupBy),
    points: [...Map.groupBy(members, xOf)]
      .map(([x, atX]) => ({ x, y: median(atX.map((run) => run[metric]!)), runs: atX }))
      .sort((a, b) => a.x - b.x),
  }));
}

/**
 * One line per identical setup over time. Joining runs with a different
 * workload or concurrency would draw a change that never happened.
 */
export function trendSeries(
  runs: AnalyticsRun[],
  groupBy: GroupBy,
  metric: MetricKey
): Series[] {
  return buildSeries(runs, groupBy, metric, FILTER_KEYS, (run) =>
    Date.parse(run.created_at)
  );
}

/** One line per setup measured at two or more concurrency levels. */
export function scalingSeries(
  runs: AnalyticsRun[],
  groupBy: GroupBy,
  metric: MetricKey
): Series[] {
  return buildSeries(runs, groupBy, metric, GROUP_KEYS, (run) => run.concurrency).filter(
    (series) => series.points.length > 1
  );
}

export interface ChartRow {
  x: number;
  points: Record<string, SeriesPoint>;
}

/** Merges series into one row per x, so a tooltip can list every series there. */
export function toRows(series: Series[]): ChartRow[] {
  const rows = new Map<number, Record<string, SeriesPoint>>();
  for (const { id, points } of series) {
    for (const point of points) {
      rows.set(point.x, { ...rows.get(point.x), [id]: point });
    }
  }
  return [...rows].map(([x, points]) => ({ x, points })).sort((a, b) => a.x - b.x);
}

export interface QuantizationTable {
  /** Model and engine pairs, one bar color each. */
  bases: string[];
  rows: { quantization: string; values: Record<string, number> }[];
}

export function quantizationTable(
  runs: AnalyticsRun[],
  metric: MetricKey
): QuantizationTable {
  const measured = runs.filter((run) => run.quantization && run[metric] != null);
  const baseOf = (run: AnalyticsRun) =>
    [run.model, run.engine, ...speculativeLabel(run)].join(" · ");
  const rank = (name: string) => {
    const index = PRECISION_ORDER.indexOf(name);
    return index < 0 ? PRECISION_ORDER.length : index;
  };
  const byMethod = Map.groupBy(measured, (run) => dimensionValue(run, "quantization"));
  return {
    bases: [...new Set(measured.map(baseOf))].sort(),
    rows: [...byMethod]
      .sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b))
      .map(([quantization, members]) => ({
        quantization,
        values: Object.fromEntries(
          [...Map.groupBy(members, baseOf)].map(([base, group]) => [
            base,
            median(group.map((run) => run[metric]!)),
          ])
        ),
      })),
  };
}

/** Says what a median over these runs mixes together, or null if nothing. */
export function mixtureNote(runs: AnalyticsRun[]): string | null {
  const mixed = (["workload", "concurrency", "hardware"] as const)
    .map((key) => ({ key, count: distinctValues(runs, key).length }))
    .filter(({ count }) => count > 1)
    .map(({ key, count }) =>
      key === "workload"
        ? `${count} workloads`
        : key === "concurrency"
          ? `${count} concurrency levels`
          : `${count} hardware setups`
    );
  const decodings = new Set(runs.map((run) => run.decoding ?? STANDARD_DECODING));
  if (decodings.size > 1) mixed.push("standard and speculative decoding");
  return mixed.length
    ? `Each value is a median across ${mixed.join(", ")}. Filter to one of each for a like-for-like comparison.`
    : null;
}

export function qualitySources(runs: AnalyticsRun[]): { key: string; label: string }[] {
  const sources = new Map(
    runs.flatMap((run) => run.quality.map((q) => [q.source_key, q.source_label] as const))
  );
  return [...sources].map(([key, label]) => ({ key, label }));
}

/** The run with the best value, or null when none was measured. */
export function bestRun(
  runs: AnalyticsRun[],
  metric: MetricKey,
  better: "higher" | "lower"
): AnalyticsRun | null {
  const sign = better === "higher" ? 1 : -1;
  return runs
    .filter((run) => run[metric] != null)
    .reduce<AnalyticsRun | null>(
      (best, run) => (!best || sign * (run[metric]! - best[metric]!) > 0 ? run : best),
      null
    );
}
