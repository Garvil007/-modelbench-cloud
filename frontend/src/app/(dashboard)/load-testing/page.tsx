"use client";

import { useState } from "react";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { SetupNeeded } from "@/components/data-display/setup-needed";
import { SweepProgress } from "@/components/data-display/sweep-progress";
import { ErrorNote } from "@/components/evaluation/shared";
import { PageHeader } from "@/components/layout/page-header";
import { runLabel } from "@/components/load-test/load-test-charts";
import { LoadTestResults } from "@/components/load-test/load-test-results";
import { LoadTestWizard } from "@/components/load-test/load-test-wizard";
import { errorMessage, useApi, useHeldApi } from "@/hooks/use-api";
import { usePolledJob } from "@/hooks/use-polled-job";
import { useRunId } from "@/hooks/use-run-id";
import { useWorkspace } from "@/hooks/use-workspace";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES } from "@/lib/benchmark-types";
import type { LoadTest, LoadTestCreate } from "@/lib/load-test-types";
import { repeatLoadTest } from "@/lib/rerun";

export default function LoadTestingPage() {
  const { workspace, error: workspaceError } = useWorkspace();
  const { data: options, error: optionsError } = useApi<number[]>(
    "/api/v1/load-tests/concurrency-options"
  );
  const [activeId, setActiveId] = useRunId();
  // Null follows the active run: its charts open when it ends.
  const [selected, setSelected] = useState<string[] | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const path = activeId && `/api/v1/load-tests/${activeId}`;
  const { job: active, error: pollError } = usePolledJob<LoadTest>(path);
  // The fragment is not sent. It only reloads the list when the run changes.
  const { data: runs, error: runsError } = useHeldApi<LoadTest[]>(
    `/api/v1/load-tests#${activeId}-${active?.status}`
  );
  const error = actionError ?? workspaceError ?? optionsError ?? pollError ?? runsError;
  const finished = active && TERMINAL_STATUSES.includes(active.status) ? [active.id] : [];

  async function start(payload: LoadTestCreate) {
    setSubmitting(true);
    setActionError(null);
    try {
      const created = await apiFetch<LoadTest>("/api/v1/load-tests", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setSelected(null);
      setActiveId(created.id);
    } catch (caught) {
      setActionError(errorMessage(caught, "The load test could not be started"));
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel() {
    setActionError(null);
    await apiFetch(`${path}/cancel`, { method: "POST" }).catch((caught: unknown) =>
      setActionError(errorMessage(caught, "The load test could not be cancelled"))
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Load Testing"
        description="See how throughput and latency change as more requests run at the same time."
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {(!workspace || !options) && !error && <TableRowsSkeleton />}
        {workspace &&
          (workspace.models.length === 0 || workspace.engines.length === 0 ? (
            <SetupNeeded workspace={workspace} />
          ) : (
            options && (
              <LoadTestWizard
                workspace={workspace}
                concurrencyOptions={options}
                submitting={submitting}
                onStart={(payload) => void start(payload)}
              />
            )
          ))}

        {error && <ErrorNote>{error}</ErrorNote>}

        {active && (
          <SweepProgress
            title={`Live progress: ${runLabel(active)}`}
            status={active.status}
            steps={active.concurrency_levels.map((level) => `Concurrency ${level}`)}
            current={
              active.current_concurrency
                ? `Concurrency ${active.current_concurrency}`
                : null
            }
            error={active.error_message}
            attempt={active.attempt}
            isStarting={submitting}
            onCancel={() => void cancel()}
            onRepeat={() => void start(repeatLoadTest(active))}
          />
        )}

        {runs && runs.length > 0 && (
          <LoadTestResults
            runs={runs}
            workspace={workspace}
            selected={selected ?? finished}
            onSelectedChange={setSelected}
            onFollow={(id) => {
              setActionError(null);
              setSelected(null);
              setActiveId(id);
            }}
          />
        )}
      </div>
    </div>
  );
}
