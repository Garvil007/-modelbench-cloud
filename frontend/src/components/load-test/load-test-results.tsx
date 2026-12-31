"use client";

import { useEffect, useState } from "react";
import { ChartSkeleton } from "@/components/data-display/loading-state";
import { JobStatus } from "@/components/data-display/job-status";
import { ErrorNote } from "@/components/evaluation/shared";
import { LoadTestCharts, runLabel } from "@/components/load-test/load-test-charts";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { errorMessage } from "@/hooks/use-api";
import { runNames, type Workspace } from "@/hooks/use-workspace";
import { SERIES_SLOTS } from "@/lib/analytics";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES } from "@/lib/benchmark-types";
import type { LoadTest, LoadTestDetail } from "@/lib/load-test-types";
import { formatDateTime } from "@/lib/report-types";

function useLoadTestDetails(ids: string[]) {
  const key = ids.join(",");
  const [state, setState] = useState<{
    key: string;
    details: LoadTestDetail[];
    error: string | null;
  }>({ key: "", details: [], error: null });

  useEffect(() => {
    if (!key) return;
    let isStale = false;
    Promise.all(
      key
        .split(",")
        .map((id) => apiFetch<LoadTestDetail>(`/api/v1/load-tests/${id}/results`))
    )
      .then((details) => {
        if (!isStale) setState({ key, details, error: null });
      })
      .catch((error: unknown) => {
        if (!isStale)
          setState({
            key,
            details: [],
            error: errorMessage(error, "The results could not be loaded"),
          });
      });
    return () => {
      isStale = true;
    };
  }, [key]);

  if (!key) return { details: [], error: null, isLoading: false };
  return { ...state, isLoading: state.key !== key };
}

/** The list of past load tests and the charts of the selected ones. */
export function LoadTestResults({
  runs,
  workspace,
  selected,
  onSelectedChange,
  onFollow,
}: {
  runs: LoadTest[];
  workspace: Workspace | null;
  selected: string[];
  onSelectedChange: (ids: string[]) => void;
  /** Shows the progress of a run, and why it failed. */
  onFollow: (id: string) => void;
}) {
  const { details, error, isLoading } = useLoadTestDetails(selected);
  const isFull = selected.length >= SERIES_SLOTS;

  return (
    <>
      <Card>
        <CardHeader>
          <CardTitle>Past load tests</CardTitle>
          <CardDescription>
            Select one to see its charts, or several to compare them.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ul className="flex flex-col divide-y">
            {runs.map((run) => {
              const { model, engine, isDemoEngine } = runNames(workspace, run);
              const isSelected = selected.includes(run.id);
              return (
                <li key={run.id} className="flex items-center justify-between gap-2">
                  <label className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 py-2 text-sm">
                    <input
                      type="checkbox"
                      className="accent-primary"
                      checked={isSelected}
                      disabled={
                        !TERMINAL_STATUSES.includes(run.status) || (isFull && !isSelected)
                      }
                      onChange={() =>
                        onSelectedChange(
                          isSelected
                            ? selected.filter((id) => id !== run.id)
                            : [...selected, run.id]
                        )
                      }
                    />
                    <span className="font-medium">{runLabel(run)}</span>
                    <JobStatus status={run.status} />
                    {isDemoEngine && <DemoBadge />}
                    <span className="text-xs text-muted-foreground">
                      {model} on {engine} · levels {run.concurrency_levels.join(", ")} ·{" "}
                      {formatDateTime(run.created_at)}
                    </span>
                  </label>
                  {run.status !== "completed" && (
                    <Button
                      variant="outline"
                      size="sm"
                      aria-label={`Show progress of ${runLabel(run)}`}
                      onClick={() => onFollow(run.id)}
                    >
                      Show
                    </Button>
                  )}
                </li>
              );
            })}
          </ul>
        </CardContent>
      </Card>
      {error && <ErrorNote>{error}</ErrorNote>}
      {isLoading && details.length === 0 && <ChartSkeleton />}
      {selected.length > 0 && details.length > 0 && <LoadTestCharts runs={details} />}
    </>
  );
}
