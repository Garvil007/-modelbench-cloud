import { FlaskConical } from "lucide-react";
import { EmptyState } from "@/components/data-display/empty-state";
import { JobStatus } from "@/components/data-display/job-status";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { runNames, type Workspace } from "@/hooks/use-workspace";
import type { BenchmarkJob } from "@/lib/benchmark-types";
import { formatDateTime } from "@/lib/report-types";
import { SPECULATIVE_METHOD_LABELS } from "@/lib/speculative-types";

function source(job: BenchmarkJob): string {
  if (job.load_test_id) return "Load test";
  return job.quantization_comparison_id ? "Quantization" : "Benchmark";
}

export function BenchmarkHistory({
  jobs,
  workspace,
  selectedId,
  onSelect,
}: {
  jobs: BenchmarkJob[];
  workspace: Workspace | null;
  selectedId?: string | null;
  /** Without it, the list only informs. */
  onSelect?: (id: string) => void;
}) {
  if (jobs.length === 0) {
    return (
      <EmptyState
        icon={FlaskConical}
        title="No runs yet"
        description="Benchmarks, load tests and quantization runs appear here."
      />
    );
  }
  return (
    <div className="rounded-lg border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Model</TableHead>
            <TableHead>Engine</TableHead>
            <TableHead>Workload</TableHead>
            <TableHead>Status</TableHead>
            <TableHead>Started</TableHead>
            {onSelect && (
              <TableHead>
                <span className="sr-only">Actions</span>
              </TableHead>
            )}
          </TableRow>
        </TableHeader>
        <TableBody>
          {jobs.map((job) => {
            const { model, engine, isDemoEngine } = runNames(workspace, job);
            return (
              <TableRow
                key={job.id}
                data-state={job.id === selectedId ? "selected" : undefined}
              >
                <TableCell className="max-w-56">
                  <span className="block truncate font-medium" title={model}>
                    {model}
                  </span>
                  {(job.is_demo || isDemoEngine) && <DemoBadge />}
                </TableCell>
                <TableCell>{engine}</TableCell>
                <TableCell className="tabular-nums">
                  {source(job)}
                  {job.quantization ? `, ${job.quantization.toUpperCase()}` : ""}
                  {job.speculative_decoding?.method
                    ? `, ${SPECULATIVE_METHOD_LABELS[job.speculative_decoding.method]}`
                    : ""}
                  <span className="block text-xs text-muted-foreground">
                    {job.num_requests} requests, concurrency {job.concurrency}
                  </span>
                </TableCell>
                <TableCell>
                  <JobStatus status={job.status} />
                </TableCell>
                <TableCell>{formatDateTime(job.created_at)}</TableCell>
                {onSelect && (
                  <TableCell>
                    <Button
                      variant="outline"
                      size="sm"
                      aria-pressed={job.id === selectedId}
                      onClick={() => onSelect(job.id)}
                    >
                      View
                    </Button>
                  </TableCell>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}
