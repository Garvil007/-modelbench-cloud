"use client";

import { useState } from "react";
import { FileText } from "lucide-react";
import { errorMessage, useApi } from "@/hooks/use-api";
import type { AnalyticsRun, AnalyticsRunList } from "@/lib/analytics-types";
import { apiFetch } from "@/lib/api-client";
import {
  formatDateTime,
  type ReportCreate,
  type ReportDetail,
} from "@/lib/report-types";
import { EmptyState } from "@/components/data-display/empty-state";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { ErrorNote, Field, Select } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

const MAX_TITLE_LENGTH = 255;

function runLabel(run: AnalyticsRun): string {
  return [
    run.is_demo ? "[Demo data]" : null,
    run.model,
    run.engine,
    run.quantization?.toUpperCase(),
    `concurrency ${run.concurrency}`,
    formatDateTime(run.created_at),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function ReportForm({ onCreated }: { onCreated: (report: ReportDetail) => void }) {
  const { data, error: loadError } = useApi<AnalyticsRunList>(
    "/api/v1/analytics/runs?limit=1000"
  );
  const [jobId, setJobId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [title, setTitle] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (loadError) return <ErrorNote>{loadError}</ErrorNote>;
  if (!data) return <TableRowsSkeleton rows={2} />;
  if (data.runs.length === 0) {
    return (
      <EmptyState
        icon={FileText}
        title="No completed benchmarks"
        description="Run a benchmark first. You can generate a report as soon as it completes."
      />
    );
  }

  const runs = data.runs.toReversed();
  const selected = runs.find((run) => run.id === jobId);
  const baselines = runs.filter(
    (run) => run.id !== jobId && run.is_demo === selected?.is_demo
  );

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    const payload: ReportCreate = {
      job_id: jobId,
      ...(baselineId && { baseline_job_id: baselineId }),
      ...(title.trim() && { title: title.trim() }),
    };
    setIsSubmitting(true);
    setError(null);
    try {
      const report = await apiFetch<ReportDetail>("/api/v1/reports", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setTitle("");
      onCreated(report);
    } catch (err) {
      setError(errorMessage(err, "Can't reach the API"));
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Generate a report</CardTitle>
      </CardHeader>
      <CardContent>
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div className="grid gap-4 lg:grid-cols-2">
            <Field
              label="Completed benchmark"
              htmlFor="report-job"
              hint={
                data.total > runs.length
                  ? `Showing the latest ${runs.length} of ${data.total} runs.`
                  : undefined
              }
            >
              <Select
                id="report-job"
                value={jobId}
                onChange={(event) => {
                  setJobId(event.target.value);
                  setBaselineId("");
                }}
              >
                <option value="">Select a benchmark</option>
                {runs.map((run) => (
                  <option key={run.id} value={run.id}>
                    {runLabel(run)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field
              label="Baseline (optional)"
              htmlFor="report-baseline"
              hint="Left on automatic, quantization runs use the baseline of their comparison."
            >
              <Select
                id="report-baseline"
                value={baselineId}
                disabled={!selected}
                onChange={(event) => setBaselineId(event.target.value)}
              >
                <option value="">Automatic</option>
                {baselines.map((run) => (
                  <option key={run.id} value={run.id}>
                    {runLabel(run)}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <div className="flex flex-wrap items-end gap-4">
            <div className="min-w-60 flex-1">
              <Field label="Title (optional)" htmlFor="report-title">
                <Input
                  id="report-title"
                  value={title}
                  maxLength={MAX_TITLE_LENGTH}
                  placeholder="Named after the model and engine"
                  onChange={(event) => setTitle(event.target.value)}
                />
              </Field>
            </div>
            <Button type="submit" disabled={!selected || isSubmitting}>
              {isSubmitting ? "Generating…" : "Generate report"}
            </Button>
          </div>
          {selected?.is_demo && (
            <p className="text-sm text-muted-foreground">
              This run holds demo data. The report and every download will say so.
            </p>
          )}
          {error && <ErrorNote>{error}</ErrorNote>}
        </form>
      </CardContent>
    </Card>
  );
}
