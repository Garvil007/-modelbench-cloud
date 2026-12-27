import { StatusBadge } from "@/components/data-display/status-badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { BenchmarkJob, BenchmarkResult } from "@/lib/benchmark-types";

const STATUS_MAP: Record<string, { status: "neutral" | "running" | "success" | "error"; label: string }> = {
  pending: { status: "neutral", label: "Pending" },
  queued: { status: "neutral", label: "Queued" },
  initializing: { status: "running", label: "Initializing" },
  running: { status: "running", label: "Running" },
  completed: { status: "success", label: "Completed" },
  failed: { status: "error", label: "Failed" },
  cancelled: { status: "error", label: "Cancelled" },
};

function Metric({ label, value, unit }: { label: string; value: string; unit?: string }) {
  return (
    <div className="flex flex-col rounded-lg border border-border p-3">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-lg font-semibold tabular-nums">
        {value}
        {unit ? <span className="ml-1 text-xs font-normal text-muted-foreground">{unit}</span> : null}
      </span>
    </div>
  );
}

export function BenchmarkProgress({ job }: { job: BenchmarkJob }) {
  const mapped = STATUS_MAP[job.status] ?? STATUS_MAP.pending;
  const pct = job.num_requests > 0 ? Math.min(100, (job.completed_requests / job.num_requests) * 100) : 0;

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between">
        <CardTitle>Live progress</CardTitle>
        <StatusBadge status={mapped.status}>{mapped.label}</StatusBadge>
      </CardHeader>
      <CardContent className="flex flex-col gap-2">
        <div className="h-2 w-full overflow-hidden rounded-full bg-accent">
          <div className="h-full bg-primary transition-all" style={{ width: `${pct}%` }} />
        </div>
        <span className="text-xs text-muted-foreground">
          {job.completed_requests} / {job.num_requests} requests completed
        </span>
        {job.error_message && (
          <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
            {job.error_message}
          </p>
        )}
      </CardContent>
    </Card>
  );
}

export function BenchmarkResultsView({ result }: { result: BenchmarkResult }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Results</CardTitle>
      </CardHeader>
      <CardContent className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
        <Metric label="TTFT (avg)" value={result.ttft_avg_ms.toFixed(0)} unit="ms" />
        <Metric label="TTFT P50" value={result.ttft_p50_ms.toFixed(0)} unit="ms" />
        <Metric label="TTFT P90" value={result.ttft_p90_ms.toFixed(0)} unit="ms" />
        <Metric label="TTFT P99" value={result.ttft_p99_ms.toFixed(0)} unit="ms" />
        <Metric label="Latency (avg)" value={result.latency_avg_ms.toFixed(0)} unit="ms" />
        <Metric label="Latency P50" value={result.latency_p50_ms.toFixed(0)} unit="ms" />
        <Metric label="Latency P90" value={result.latency_p90_ms.toFixed(0)} unit="ms" />
        <Metric label="Latency P99" value={result.latency_p99_ms.toFixed(0)} unit="ms" />
        <Metric label="Output tok/s" value={result.throughput_tokens_per_sec.toFixed(1)} />
        <Metric label="Total tok/s" value={result.total_tokens_per_sec.toFixed(1)} />
        <Metric label="Requests/s" value={result.requests_per_sec.toFixed(2)} />
        <Metric label="Error rate" value={`${(result.error_rate * 100).toFixed(1)}%`} />
        <Metric label="Input tokens" value={String(result.input_token_count)} />
        <Metric label="Output tokens" value={String(result.total_tokens_generated)} />
        <Metric label="Requests" value={`${result.successful_requests}/${result.total_requests}`} />
        <Metric label="Duration" value={result.duration_seconds.toFixed(1)} unit="s" />
      </CardContent>
    </Card>
  );
}
