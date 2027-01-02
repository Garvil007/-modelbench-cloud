import { JobStatus } from "@/components/data-display/job-status";
import { SpeculativeSummary } from "@/components/benchmark/speculative-summary";
import { MetricHelp } from "@/components/data-display/metric-help";
import { ErrorNote } from "@/components/evaluation/shared";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { BenchmarkJob, BenchmarkResult } from "@/lib/benchmark-types";
import type { METRIC_HELP } from "@/lib/metric-help";
import type { SpeculativeDecoding } from "@/lib/speculative-types";

const NOT_MEASURED = "—";

export function BenchmarkProgress({
  job,
  action,
}: {
  job: BenchmarkJob;
  action?: React.ReactNode;
}) {
  return (
    <section aria-label="Live progress">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <CardTitle>Live progress</CardTitle>
          <div className="flex items-center gap-2">
            <JobStatus status={job.status} />
            {action}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-2">
          <progress
            aria-label="Requests finished"
            className="h-2 w-full overflow-hidden rounded-full [&::-moz-progress-bar]:bg-primary [&::-webkit-progress-bar]:bg-accent [&::-webkit-progress-value]:bg-primary"
            max={job.num_requests}
            value={job.completed_requests}
          />
          <span className="text-xs text-muted-foreground">
            {job.completed_requests} of {job.num_requests} requests finished
          </span>
          {job.error_message && <ErrorNote>{job.error_message}</ErrorNote>}
        </CardContent>
      </Card>
    </section>
  );
}

function Metric({
  label,
  help,
  children,
}: {
  label: string;
  help?: keyof typeof METRIC_HELP;
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-0.5 rounded-lg border p-3">
      <dt className="flex items-center gap-1 text-xs text-muted-foreground">
        {label}
        {help && <MetricHelp label={label} metric={help} />}
      </dt>
      <dd className="text-lg font-semibold tabular-nums">{children}</dd>
    </div>
  );
}

type Timing = "ttft" | "latency";
const STATISTICS = ["avg", "p50", "p90", "p95", "p99"] as const;

function TimingRow({
  label,
  timing,
  result,
}: {
  label: string;
  timing: Timing;
  result: BenchmarkResult;
}) {
  // The API sends 0 for a timing that no request could provide.
  const isMeasured = result.successful_requests > 0 && result[`${timing}_avg_ms`] > 0;
  return (
    <TableRow>
      <TableHead scope="row">
        <span className="flex items-center gap-1">
          {label} <MetricHelp label={label} metric={timing} />
        </span>
      </TableHead>
      {STATISTICS.map((statistic) => (
        <TableCell key={statistic} className="text-right tabular-nums">
          {isMeasured
            ? `${result[`${timing}_${statistic}_ms`].toLocaleString("en-US", { maximumFractionDigits: 0 })} ms`
            : NOT_MEASURED}
        </TableCell>
      ))}
    </TableRow>
  );
}

function tokenNote(result: BenchmarkResult): string {
  return result.hardware_metadata?.token_counts === "engine"
    ? "Token counts come from the engine's tokenizer."
    : "Token counts are estimated from the text length, so throughput is an estimate too.";
}

export function BenchmarkResultsView({
  result,
  isDemo,
  speculative,
}: {
  result: BenchmarkResult;
  isDemo: boolean;
  /** What the run was started with. Empty for a standard run. */
  speculative?: SpeculativeDecoding | null;
}) {
  const hasSuccess = result.successful_requests > 0;
  const measured = (value: number, digits: number, unit: string) =>
    hasSuccess ? `${value.toFixed(digits)} ${unit}` : NOT_MEASURED;

  return (
    <Card>
      <CardHeader className="flex flex-row items-center gap-2">
        <CardTitle>Results</CardTitle>
        {isDemo && <DemoBadge />}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {speculative && (
          <SpeculativeSummary
            settings={speculative}
            metadata={result.hardware_metadata}
          />
        )}
        <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Metric label="Output throughput" help="throughput">
            {measured(result.throughput_tokens_per_sec, 1, "tok/s")}
          </Metric>
          <Metric label="Requests per second" help="requests">
            {measured(result.requests_per_sec, 2, "req/s")}
          </Metric>
          <Metric label="Error rate" help="errorRate">
            {(result.error_rate * 100).toFixed(1)}%
          </Metric>
          <Metric label="Average queue wait" help="queueWait">
            {result.queue_wait_avg_ms.toFixed(0)} ms
          </Metric>
          <Metric label="Total throughput" help="totalThroughput">
            {measured(result.total_tokens_per_sec, 1, "tok/s")}
          </Metric>
          <Metric label="Successful requests">
            {result.successful_requests} of {result.total_requests}
          </Metric>
          <Metric label="Input / output tokens">
            {result.input_token_count.toLocaleString("en-US")} /{" "}
            {result.total_tokens_generated.toLocaleString("en-US")}
          </Metric>
          <Metric label="Duration">{result.duration_seconds.toFixed(1)} s</Metric>
        </dl>

        <div className="rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>
                  <span className="flex items-center gap-1">
                    Timing <MetricHelp label="Percentiles" metric="percentile" />
                  </span>
                </TableHead>
                {STATISTICS.map((statistic) => (
                  <TableHead key={statistic} className="text-right">
                    {statistic === "avg" ? "Average" : statistic.toUpperCase()}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              <TimingRow label="Time to first token" timing="ttft" result={result} />
              <TimingRow label="Latency" timing="latency" result={result} />
            </TableBody>
          </Table>
        </div>
        <p className="text-xs text-muted-foreground">{tokenNote(result)}</p>
      </CardContent>
    </Card>
  );
}
