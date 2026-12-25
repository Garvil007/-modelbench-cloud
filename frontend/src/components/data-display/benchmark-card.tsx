import { FlaskConical } from "lucide-react";
import { StatusBadge } from "@/components/data-display/status-badge";

export interface BenchmarkCardData {
  id: string;
  name: string;
  modelName: string;
  engine: string;
  status: "queued" | "running" | "completed" | "failed";
}

const statusMap = {
  queued: { status: "neutral" as const, label: "Queued" },
  running: { status: "running" as const, label: "Running" },
  completed: { status: "success" as const, label: "Completed" },
  failed: { status: "error" as const, label: "Failed" },
};

export function BenchmarkCard({ job }: { job: BenchmarkCardData }) {
  const { status, label } = statusMap[job.status];

  return (
    <div className="flex items-center justify-between gap-4 rounded-lg border border-border bg-card p-4 transition-colors hover:border-foreground/15">
      <div className="flex items-center gap-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-md bg-accent">
          <FlaskConical className="h-4 w-4 text-accent-foreground" />
        </div>
        <div className="flex flex-col">
          <span className="text-sm font-medium">{job.name}</span>
          <span className="text-xs text-muted-foreground">
            {job.modelName} · {job.engine}
          </span>
        </div>
      </div>
      <StatusBadge status={status}>{label}</StatusBadge>
    </div>
  );
}
