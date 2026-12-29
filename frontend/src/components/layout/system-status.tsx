"use client";

import { useEffect, useState } from "react";
import { StatusBadge } from "@/components/data-display/status-badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type { HealthStatus } from "@/lib/auth-types";

const REFRESH_INTERVAL_MS = 30_000;

function useHealth(): { health: HealthStatus | null; error: string | null } {
  const [state, setState] = useState<{
    health: HealthStatus | null;
    error: string | null;
  }>({
    health: null,
    error: null,
  });

  useEffect(() => {
    let isStopped = false;
    async function refresh() {
      const next = await apiFetch<HealthStatus>("/api/v1/health").then(
        (health) => ({ health, error: null }),
        (error: unknown) => ({
          health: null,
          error: errorMessage(error, "Status unavailable"),
        })
      );
      if (!isStopped) setState(next);
    }
    void refresh();
    const timer = setInterval(refresh, REFRESH_INTERVAL_MS);
    return () => {
      isStopped = true;
      clearInterval(timer);
    };
  }, []);

  return state;
}

export function describeProblem(health: HealthStatus): string | null {
  if (!health.database)
    return "The database is not reachable. Data cannot be loaded or saved.";
  if (!health.redis) return "The job queue is not reachable. New jobs cannot be started.";
  if (!health.worker)
    return "No worker is connected. New jobs wait in the queue until one starts.";
  return null;
}

/** Says so on every page when jobs cannot run, instead of leaving them queued silently. */
export function SystemBanner() {
  const { health, error } = useHealth();
  const problem = health ? describeProblem(health) : error;
  if (!problem) return null;
  return (
    <p role="status" className="border-b border-border bg-accent px-6 py-2 text-sm">
      {problem}
    </p>
  );
}

const COMPONENTS: {
  key: keyof Omit<HealthStatus, "status">;
  label: string;
  missing: string;
}[] = [
  { key: "database", label: "Database", missing: "Not reachable" },
  { key: "redis", label: "Job queue", missing: "Not reachable" },
  { key: "worker", label: "CPU worker", missing: "Not connected" },
  { key: "gpu_worker", label: "GPU worker", missing: "Not connected" },
];

export function SystemStatusCard() {
  const { health, error } = useHealth();
  return (
    <Card>
      <CardHeader>
        <CardTitle>System status</CardTitle>
        <CardDescription>
          GPU engines can only be used while a GPU worker is connected.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {error && <p className="text-sm text-destructive">{error}</p>}
        {health && (
          <dl className="flex flex-col gap-2 text-sm">
            {COMPONENTS.map(({ key, label, missing }) => (
              <div key={key} className="flex items-center justify-between">
                <dt>{label}</dt>
                <dd>
                  <StatusBadge
                    status={
                      health[key] ? "success" : key === "gpu_worker" ? "neutral" : "error"
                    }
                  >
                    {health[key] ? "Connected" : missing}
                  </StatusBadge>
                </dd>
              </div>
            ))}
          </dl>
        )}
      </CardContent>
    </Card>
  );
}
