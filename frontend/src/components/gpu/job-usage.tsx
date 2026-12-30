"use client";

import { useState } from "react";
import { ErrorNote, Field, Select } from "@/components/evaluation/shared";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useApi } from "@/hooks/use-api";
import { runNames, useWorkspace } from "@/hooks/use-workspace";
import type { BenchmarkJob } from "@/lib/benchmark-types";
import type { JobResourceUsage } from "@/lib/gpu-types";
import { formatDateTime } from "@/lib/report-types";

/** The GPU readings taken while one benchmark ran. */
export function JobUsage() {
  const { workspace } = useWorkspace();
  const { data: jobs, error: jobsError } = useApi<BenchmarkJob[]>(
    "/api/v1/benchmarks?status=completed&limit=50"
  );
  const [jobId, setJobId] = useState("");
  const { data: usage, error: usageError } = useApi<JobResourceUsage>(
    jobId ? `/api/v1/gpu/jobs/${jobId}/usage` : null
  );
  const error = jobsError ?? usageError;

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm font-medium">GPU use of one benchmark</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div className="max-w-xl">
          <Field label="Completed benchmark" htmlFor="gpu-job">
            <Select
              id="gpu-job"
              value={jobId}
              disabled={!jobs?.length}
              onChange={(event) => setJobId(event.target.value)}
            >
              <option value="">
                {jobs?.length === 0 ? "No completed benchmark yet" : "Choose a benchmark"}
              </option>
              {jobs?.map((job) => {
                const { model, engine } = runNames(workspace, job);
                return (
                  <option key={job.id} value={job.id}>
                    {model} on {engine}, {formatDateTime(job.created_at)}
                  </option>
                );
              })}
            </Select>
          </Field>
        </div>
        {error && <ErrorNote>{error}</ErrorNote>}
        {usage && <p className="text-sm">{describe(usage)}</p>}
      </CardContent>
    </Card>
  );
}

function describe({ samples, peak }: JobResourceUsage): string {
  if (samples.length === 0)
    return "No GPU readings were taken during this benchmark. It ran without a GPU, or it was too short.";
  const facts = [
    peak.peak_gpu_memory_used_mb !== null &&
      `highest memory use ${(peak.peak_gpu_memory_used_mb / 1024).toFixed(1)} GB`,
    peak.peak_gpu_utilization_percent !== null &&
      `highest utilization ${peak.peak_gpu_utilization_percent.toFixed(0)}%`,
  ].filter(Boolean);
  return `${samples.length} readings: ${facts.join(", ") || "the GPU reported no values"}.`;
}
