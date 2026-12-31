"use client";

import { useState } from "react";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES, type BenchmarkJobStatus } from "@/lib/benchmark-types";
import { runLabel, type EvaluationRun } from "@/lib/evaluation-types";
import { canRepeat, repeatEvaluation } from "@/lib/rerun";
import { errorMessage } from "@/hooks/use-api";
import { ComparisonPanel } from "@/components/evaluation/comparison-panel";
import {
  FailedExamples,
  QualityMetrics,
  RunConfiguration,
} from "@/components/evaluation/run-results";
import { ErrorNote } from "@/components/evaluation/shared";
import { ResumedNote } from "@/components/data-display/resumed-note";
import { StatusBadge } from "@/components/data-display/status-badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const STATUSES: Record<
  BenchmarkJobStatus,
  { status: "neutral" | "running" | "success" | "error"; label: string }
> = {
  pending: { status: "neutral", label: "Pending" },
  queued: { status: "neutral", label: "Queued" },
  initializing: { status: "running", label: "Initializing" },
  running: { status: "running", label: "Running" },
  completed: { status: "success", label: "Completed" },
  failed: { status: "error", label: "Failed" },
  cancelled: { status: "neutral", label: "Cancelled" },
};

const PHASES = {
  generating: "Generating responses",
  scoring: "Calculating metrics",
  judging: "Asking the judge",
};

export function RunStatus({ status }: { status: BenchmarkJobStatus }) {
  return (
    <StatusBadge status={STATUSES[status].status}>{STATUSES[status].label}</StatusBadge>
  );
}

interface RunPanelProps {
  run: EvaluationRun;
  baselines: EvaluationRun[];
  onChanged: (run: EvaluationRun) => void;
  onStarted: (run: EvaluationRun) => void;
}

export function RunPanel({ run, baselines, onChanged, onStarted }: RunPanelProps) {
  const [error, setError] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const isActive = !TERMINAL_STATUSES.includes(run.status);

  async function cancel() {
    setError(null);
    try {
      onChanged(
        await apiFetch<EvaluationRun>(`/api/v1/evaluations/${run.id}/cancel`, {
          method: "POST",
        })
      );
    } catch (err) {
      setError(errorMessage(err, "Failed to stop the evaluation"));
    }
  }

  async function repeat() {
    setError(null);
    setIsStarting(true);
    try {
      onStarted(
        await apiFetch<EvaluationRun>("/api/v1/evaluations", {
          method: "POST",
          body: JSON.stringify(repeatEvaluation(run)),
        })
      );
    } catch (err) {
      setError(errorMessage(err, "Failed to start the evaluation"));
    } finally {
      setIsStarting(false);
    }
  }

  return (
    <>
      <Card>
        <CardHeader className="flex flex-row items-center justify-between">
          <CardTitle>{runLabel(run)}</CardTitle>
          <div className="flex items-center gap-2">
            <RunStatus status={run.status} />
            {isActive && (
              <Button variant="outline" size="sm" onClick={cancel}>
                Stop
              </Button>
            )}
            {canRepeat(run) && (
              <Button variant="outline" size="sm" disabled={isStarting} onClick={repeat}>
                Run again
              </Button>
            )}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {isActive && (
            <div className="flex flex-col gap-1.5 text-sm">
              <span>
                {run.current_phase ? PHASES[run.current_phase] : "Waiting for a worker"}:{" "}
                {run.completed_examples} of {run.total_examples} generated
              </span>
              <progress
                className="h-2 w-full"
                aria-label="Responses generated"
                value={run.completed_examples}
                max={run.total_examples}
              />
            </div>
          )}
          <ResumedNote attempt={run.attempt} />
          {error && <ErrorNote>{error}</ErrorNote>}
          {run.error_message && <ErrorNote>{run.error_message}</ErrorNote>}
          <RunConfiguration run={run} />
        </CardContent>
      </Card>
      {run.summary && <QualityMetrics summary={run.summary} />}
      {run.status === "completed" && <ComparisonPanel run={run} baselines={baselines} />}
      {run.summary && <FailedExamples runId={run.id} />}
    </>
  );
}
