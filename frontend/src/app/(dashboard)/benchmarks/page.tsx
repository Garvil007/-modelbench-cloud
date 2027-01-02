"use client";

import Link from "next/link";
import { useState } from "react";
import { BenchmarkHistory } from "@/components/benchmark/benchmark-history";
import {
  BenchmarkProgress,
  BenchmarkResultsView,
} from "@/components/benchmark/benchmark-results";
import { BenchmarkWizard } from "@/components/benchmark/benchmark-wizard";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { SetupNeeded } from "@/components/data-display/setup-needed";
import { ErrorNote } from "@/components/evaluation/shared";
import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { errorMessage, useApi, useHeldApi } from "@/hooks/use-api";
import { usePolledJob } from "@/hooks/use-polled-job";
import { useRunId } from "@/hooks/use-run-id";
import { runNames, useWorkspace } from "@/hooks/use-workspace";
import { apiFetch } from "@/lib/api-client";
import {
  TERMINAL_STATUSES,
  type BenchmarkJob,
  type BenchmarkJobCreate,
  type BenchmarkJobDetail,
  type GpuDevice,
} from "@/lib/benchmark-types";
import { canRepeat, repeatBenchmark } from "@/lib/rerun";

export default function BenchmarksPage() {
  const { workspace, error: workspaceError } = useWorkspace();
  const { data: gpuDevices } = useApi<GpuDevice[]>("/api/v1/gpu/devices");
  const [activeId, setActiveId] = useRunId();
  const [submitting, setSubmitting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const path = activeId && `/api/v1/benchmarks/${activeId}`;
  const { job, error: pollError } = usePolledJob<BenchmarkJob>(path);
  const isFinished = job !== null && TERMINAL_STATUSES.includes(job.status);
  const { data: detail, error: detailError } = useApi<BenchmarkJobDetail>(
    path && isFinished ? `${path}/results` : null
  );
  // The fragment is not sent. It only reloads the list when the run changes.
  const { data: jobs, error: historyError } = useHeldApi<BenchmarkJob[]>(
    `/api/v1/benchmarks?limit=20#${activeId}-${job?.status}`
  );
  const error = actionError ?? workspaceError ?? pollError ?? detailError ?? historyError;

  // A step of a load test or comparison only makes sense as part of it.
  const isStep = job?.load_test_id != null || job?.quantization_comparison_id != null;

  async function start(payload: BenchmarkJobCreate) {
    setSubmitting(true);
    setActionError(null);
    try {
      const created = await apiFetch<BenchmarkJob>("/api/v1/benchmarks", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setActiveId(created.id);
    } catch (caught) {
      setActionError(errorMessage(caught, "The benchmark could not be started"));
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel() {
    setActionError(null);
    await apiFetch(`${path}/cancel`, { method: "POST" }).catch((caught: unknown) =>
      setActionError(errorMessage(caught, "The benchmark could not be cancelled"))
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Benchmark Lab"
        description="Measure latency and throughput of one model on one engine."
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {!workspace && !workspaceError && <TableRowsSkeleton />}
        {workspace &&
          (workspace.models.length === 0 || workspace.engines.length === 0 ? (
            <SetupNeeded workspace={workspace} />
          ) : (
            <BenchmarkWizard
              workspace={workspace}
              gpuDevices={gpuDevices ?? []}
              submitting={submitting}
              onStart={(payload) => void start(payload)}
            />
          ))}

        {error && <ErrorNote>{error}</ErrorNote>}

        {job && (
          <BenchmarkProgress
            job={job}
            action={
              isFinished ? (
                (job.status === "completed" && (
                  <Button
                    variant="outline"
                    size="sm"
                    nativeButton={false}
                    render={<Link href="/reports" />}
                  >
                    Create a report
                  </Button>
                )) ||
                (canRepeat(job) && !isStep && (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={submitting}
                    onClick={() => void start(repeatBenchmark(job))}
                  >
                    Run again
                  </Button>
                ))
              ) : (
                <Button variant="outline" size="sm" onClick={() => void cancel()}>
                  Cancel
                </Button>
              )
            }
          />
        )}
        {job && detail?.result && (
          <BenchmarkResultsView
            result={detail.result}
            speculative={job.speculative_decoding}
            isDemo={job.is_demo || runNames(workspace, job).isDemoEngine}
          />
        )}

        <section aria-labelledby="history-title" className="flex flex-col gap-3">
          <h2 id="history-title" className="text-sm font-medium">
            Recent runs
          </h2>
          {!jobs && !historyError && <TableRowsSkeleton rows={3} />}
          {jobs && (
            <BenchmarkHistory
              jobs={jobs}
              workspace={workspace}
              selectedId={activeId}
              onSelect={(id) => {
                setActionError(null);
                setActiveId(id);
              }}
            />
          )}
        </section>
      </div>
    </div>
  );
}
