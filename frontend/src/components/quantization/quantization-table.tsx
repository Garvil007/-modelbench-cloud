import { MetricHelp } from "@/components/data-display/metric-help";
import { DemoBadge } from "@/components/reports/demo-badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { METRIC_HELP } from "@/lib/metric-help";
import {
  methodLabel,
  type QuantizationComparisonDetail,
  type QuantizationComparisonRow,
} from "@/lib/quantization-types";

type ColumnKey =
  | "model_load_time_seconds"
  | "peak_gpu_memory_mb"
  | "throughput_tokens_per_sec"
  | "latency_p95_ms"
  | "ttft_avg_ms";

const COLUMNS: {
  key: ColumnKey;
  label: string;
  unit: string;
  digits: number;
  help: keyof typeof METRIC_HELP;
}[] = [
  {
    key: "throughput_tokens_per_sec",
    label: "Throughput",
    unit: "tok/s",
    digits: 1,
    help: "throughput",
  },
  { key: "latency_p95_ms", label: "P95 latency", unit: "ms", digits: 0, help: "latency" },
  { key: "ttft_avg_ms", label: "Average TTFT", unit: "ms", digits: 0, help: "ttft" },
  {
    key: "peak_gpu_memory_mb",
    label: "Peak GPU memory",
    unit: "MB",
    digits: 0,
    help: "peakMemory",
  },
  {
    key: "model_load_time_seconds",
    label: "Load time",
    unit: "s",
    digits: 2,
    help: "loadTime",
  },
];

function change(row: QuantizationComparisonRow, key: ColumnKey): string | null {
  const percent = row.pct_vs_baseline[key];
  if (row.is_baseline || percent == null) return null;
  return `${percent > 0 ? "+" : ""}${percent.toFixed(1)}%`;
}

export function QuantizationTable({
  detail,
  isDemo,
}: {
  detail: QuantizationComparisonDetail;
  isDemo: boolean;
}) {
  const diskSize = detail.comparison_table.find(
    (row) => row.model_size_disk_gb !== null
  )?.model_size_disk_gb;
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          Comparison {isDemo && <DemoBadge />}
        </CardTitle>
        <CardDescription>
          Percentages are relative to the baseline,{" "}
          {methodLabel(detail.comparison.baseline_quantization)}. Every method ran{" "}
          {detail.comparison.num_requests} requests, one at a time.
          {diskSize != null &&
            ` All methods load the same ${diskSize.toFixed(2)} GB checkpoint.`}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Method</TableHead>
                {COLUMNS.map(({ key, label, unit, help }) => (
                  <TableHead key={key} className="text-right">
                    <span className="inline-flex items-center gap-1">
                      {label} ({unit}) <MetricHelp label={label} metric={help} />
                    </span>
                  </TableHead>
                ))}
                <TableHead className="text-right">
                  <span className="inline-flex items-center gap-1">
                    Quick check <MetricHelp label="Quick check" metric="quickQuality" />
                  </span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {detail.comparison_table.map((row) => (
                <MethodRow key={row.quantization} row={row} />
              ))}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  );
}

function MethodRow({ row }: { row: QuantizationComparisonRow }) {
  return (
    <TableRow>
      <TableHead scope="row">
        {methodLabel(row.quantization)}
        {row.is_baseline && (
          <span className="ml-1.5 text-xs font-normal text-muted-foreground">
            baseline
          </span>
        )}
      </TableHead>
      {row.supported ? (
        <>
          {COLUMNS.map(({ key, digits }) => {
            const difference = change(row, key);
            return (
              <TableCell key={key} className="text-right tabular-nums">
                {row[key]?.toFixed(digits) ?? "—"}
                {difference && (
                  <span className="ml-1.5 text-xs text-muted-foreground">
                    {difference}
                  </span>
                )}
              </TableCell>
            );
          })}
          <TableCell className="text-right tabular-nums">
            {row.quality_score === null
              ? "—"
              : `${(row.quality_score * 100).toFixed(0)}%`}
          </TableCell>
        </>
      ) : (
        <TableCell
          colSpan={COLUMNS.length + 1}
          className="whitespace-normal text-muted-foreground"
        >
          Not run: {row.skip_reason ?? "this engine does not support it"}
        </TableCell>
      )}
    </TableRow>
  );
}
