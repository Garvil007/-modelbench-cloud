import { StatusBadge } from "@/components/data-display/status-badge";
import type { BenchmarkJobStatus } from "@/lib/benchmark-types";

const STATUSES: Record<
  BenchmarkJobStatus,
  { tone: "neutral" | "running" | "success" | "error"; label: string }
> = {
  pending: { tone: "neutral", label: "Pending" },
  queued: { tone: "neutral", label: "Queued" },
  initializing: { tone: "running", label: "Initializing" },
  running: { tone: "running", label: "Running" },
  completed: { tone: "success", label: "Completed" },
  failed: { tone: "error", label: "Failed" },
  cancelled: { tone: "neutral", label: "Cancelled" },
};

export function JobStatus({ status }: { status: BenchmarkJobStatus }) {
  const { tone, label } = STATUSES[status];
  return <StatusBadge status={tone}>{label}</StatusBadge>;
}
