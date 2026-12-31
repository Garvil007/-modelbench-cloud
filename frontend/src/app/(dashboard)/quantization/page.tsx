"use client";

import { useState } from "react";
import {
  ChartSkeleton,
  TableRowsSkeleton,
} from "@/components/data-display/loading-state";
import { JobStatus } from "@/components/data-display/job-status";
import { SetupNeeded } from "@/components/data-display/setup-needed";
import { SweepProgress } from "@/components/data-display/sweep-progress";
import { ErrorNote } from "@/components/evaluation/shared";
import { DemoBadge } from "@/components/reports/demo-badge";
import { PageHeader } from "@/components/layout/page-header";
import { QuantizationCharts } from "@/components/quantization/quantization-charts";
import { QuantizationForm } from "@/components/quantization/quantization-form";
import { QuantizationTable } from "@/components/quantization/quantization-table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { errorMessage, useApi, useHeldApi } from "@/hooks/use-api";
import { usePolledJob } from "@/hooks/use-polled-job";
import { useRunId } from "@/hooks/use-run-id";
import { runNames, useWorkspace, type Workspace } from "@/hooks/use-workspace";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES } from "@/lib/benchmark-types";
import {
  methodLabel,
  type QuantizationComparison,
  type QuantizationComparisonCreate,
  type QuantizationComparisonDetail,
} from "@/lib/quantization-types";
import { formatDateTime } from "@/lib/report-types";
import { repeatComparison } from "@/lib/rerun";

const API_PATH = "/api/v1/quantization-comparisons";

export default function QuantizationPage() {
  const { workspace, error: workspaceError } = useWorkspace();
  const [activeId, setActiveId] = useRunId();
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const path = activeId && `${API_PATH}/${activeId}`;
  const { job: active, error: pollError } = usePolledJob<QuantizationComparison>(path);
  const isFinished = active !== null && TERMINAL_STATUSES.includes(active.status);
  const { data: detail, error: detailError } = useApi<QuantizationComparisonDetail>(
    path && isFinished ? `${path}/results` : null
  );
  // The fragment is not sent. It only reloads the list when the run changes.
  const { data: runs, error: runsError } = useHeldApi<QuantizationComparison[]>(
    `${API_PATH}#${activeId}-${active?.status}`
  );
  const error = actionError ?? workspaceError ?? pollError ?? detailError ?? runsError;

  async function start(payload: QuantizationComparisonCreate) {
    setSubmitting(true);
    setActionError(null);
    try {
      const created = await apiFetch<QuantizationComparison>(API_PATH, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setActiveId(created.id);
    } catch (caught) {
      setActionError(errorMessage(caught, "The comparison could not be started"));
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel() {
    setActionError(null);
    await apiFetch(`${path}/cancel`, { method: "POST" }).catch((caught: unknown) =>
      setActionError(errorMessage(caught, "The comparison could not be cancelled"))
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Quantization"
        description="Compare speed, memory and basic correctness of one model at different precisions."
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {!workspace && !error && <TableRowsSkeleton />}
        {workspace &&
          (workspace.models.length === 0 || workspace.engines.length === 0 ? (
            <SetupNeeded workspace={workspace} />
          ) : (
            <QuantizationForm
              workspace={workspace}
              submitting={submitting}
              onStart={(payload) => void start(payload)}
            />
          ))}

        {error && <ErrorNote>{error}</ErrorNote>}

        {active && (
          <SweepProgress
            title="Live progress"
            status={active.status}
            steps={active.quantization_methods.map(methodLabel)}
            current={
              active.current_quantization && methodLabel(active.current_quantization)
            }
            error={active.error_message}
            attempt={active.attempt}
            isStarting={submitting}
            onCancel={() => void cancel()}
            onRepeat={() => void start(repeatComparison(active))}
          />
        )}
        {isFinished && !detail && !detailError && <ChartSkeleton />}
        {active && detail && detail.comparison_table.length > 0 && (
          <>
            <QuantizationTable
              detail={detail}
              isDemo={runNames(workspace, active).isDemoEngine}
            />
            <QuantizationCharts rows={detail.comparison_table} />
          </>
        )}

        {runs && runs.length > 0 && (
          <PastComparisons
            runs={runs}
            workspace={workspace}
            activeId={activeId}
            onSelect={(id) => {
              setActionError(null);
              setActiveId(id);
            }}
          />
        )}
      </div>
    </div>
  );
}

function PastComparisons({
  runs,
  workspace,
  activeId,
  onSelect,
}: {
  runs: QuantizationComparison[];
  workspace: Workspace | null;
  activeId: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Past comparisons</CardTitle>
      </CardHeader>
      <CardContent>
        <ul className="flex flex-col">
          {runs.map((run) => {
            const { model, engine, isDemoEngine } = runNames(workspace, run);
            return (
              <li key={run.id}>
                <button
                  type="button"
                  aria-pressed={run.id === activeId}
                  onClick={() => onSelect(run.id)}
                  className="flex w-full flex-wrap items-center gap-x-3 gap-y-1 rounded-md p-2 text-left text-sm outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring aria-pressed:bg-muted"
                >
                  <span className="font-medium">{run.name || model}</span>
                  <JobStatus status={run.status} />
                  {isDemoEngine && <DemoBadge />}
                  <span className="text-xs text-muted-foreground">
                    {run.quantization_methods.map(methodLabel).join(", ")} on {engine} ·{" "}
                    {formatDateTime(run.created_at)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </CardContent>
    </Card>
  );
}
