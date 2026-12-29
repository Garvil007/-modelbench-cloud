"use client";

import { useEffect, useState } from "react";
import { FlaskConical } from "lucide-react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type {
  BenchmarkJob,
  BenchmarkJobCreate,
  BenchmarkJobDetail,
  GpuDevice,
} from "@/lib/benchmark-types";
import { TERMINAL_STATUSES } from "@/lib/benchmark-types";
import { PageHeader } from "@/components/layout/page-header";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { EmptyState } from "@/components/data-display/empty-state";
import { BenchmarkWizard } from "@/components/benchmark/benchmark-wizard";
import {
  BenchmarkProgress,
  BenchmarkResultsView,
} from "@/components/benchmark/benchmark-results";

const POLL_INTERVAL_MS = 1500;

export default function BenchmarksPage() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [engines, setEngines] = useState<InferenceEngine[]>([]);
  const [gpuDevices, setGpuDevices] = useState<GpuDevice[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<BenchmarkJob | null>(null);
  const [result, setResult] = useState<BenchmarkJobDetail["result"]>(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      const [modelList, engineList, gpuList] = await Promise.all([
        apiFetch<RegisteredModel[]>("/api/v1/models?limit=200"),
        apiFetch<InferenceEngine[]>("/api/v1/engines"),
        apiFetch<GpuDevice[]>("/api/v1/gpu/devices"),
      ]);
      setModels(modelList);
      setEngines(engineList);
      setGpuDevices(gpuList);
      setIsLoaded(true);
    }
    load().catch((caught: unknown) =>
      setError(errorMessage(caught, "Could not load this page"))
    );
  }, []);

  useEffect(() => {
    if (!activeJobId) return;

    let cancelled = false;

    async function poll() {
      try {
        const job = await apiFetch<BenchmarkJob>(`/api/v1/benchmarks/${activeJobId}`);
        if (cancelled) return;
        setActiveJob(job);

        if (TERMINAL_STATUSES.includes(job.status)) {
          const detail = await apiFetch<BenchmarkJobDetail>(
            `/api/v1/benchmarks/${activeJobId}/results`
          );
          if (!cancelled) setResult(detail.result);
          return;
        }
        if (!cancelled) setTimeout(poll, POLL_INTERVAL_MS);
      } catch {
        if (!cancelled) setTimeout(poll, POLL_INTERVAL_MS);
      }
    }

    void poll();
    return () => {
      cancelled = true;
    };
  }, [activeJobId]);

  async function handleStart(payload: BenchmarkJobCreate) {
    async function run() {
      setSubmitting(true);
      setError(null);
      setResult(null);
      try {
        const job = await apiFetch<BenchmarkJob>("/api/v1/benchmarks", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        setActiveJob(job);
        setActiveJobId(job.id);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to start benchmark");
      } finally {
        setSubmitting(false);
      }
    }
    void run();
  }

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader title="Benchmark Lab" description="Configure and run benchmark jobs." />

      <div className="flex flex-col gap-6 px-6">
        {!isLoaded ? (
          !error && <TableRowsSkeleton />
        ) : models.length === 0 || engines.length === 0 ? (
          <EmptyState
            icon={FlaskConical}
            title="Nothing to benchmark yet"
            description="Register at least one model and configure an inference engine before running a benchmark."
          />
        ) : (
          <BenchmarkWizard
            models={models}
            engines={engines}
            gpuDevices={gpuDevices}
            submitting={submitting}
            onStart={handleStart}
          />
        )}

        {error && (
          <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
            {error}
          </p>
        )}

        {activeJob && <BenchmarkProgress job={activeJob} />}
        {result && <BenchmarkResultsView result={result} />}
      </div>
    </div>
  );
}
