"use client";

import { useEffect, useState } from "react";
import { Gauge } from "lucide-react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type { LoadTest, LoadTestCreate, LoadTestDetail } from "@/lib/load-test-types";
import { LOAD_TEST_TERMINAL_STATUSES } from "@/lib/load-test-types";
import { PageHeader } from "@/components/layout/page-header";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { EmptyState } from "@/components/data-display/empty-state";
import { StatusBadge } from "@/components/data-display/status-badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { LoadTestWizard } from "@/components/load-test/load-test-wizard";
import { LoadTestCharts } from "@/components/load-test/load-test-charts";

const POLL_INTERVAL_MS = 1500;

const STATUS_MAP: Record<
  string,
  { status: "neutral" | "running" | "success" | "error"; label: string }
> = {
  pending: { status: "neutral", label: "Pending" },
  queued: { status: "neutral", label: "Queued" },
  initializing: { status: "running", label: "Initializing" },
  running: { status: "running", label: "Running" },
  completed: { status: "success", label: "Completed" },
  failed: { status: "error", label: "Failed" },
  cancelled: { status: "error", label: "Cancelled" },
};

export default function LoadTestingPage() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [engines, setEngines] = useState<InferenceEngine[]>([]);
  const [concurrencyOptions, setConcurrencyOptions] = useState<number[]>([
    1, 2, 4, 8, 16, 32,
  ]);
  const [pastRuns, setPastRuns] = useState<LoadTest[]>([]);
  const [activeLoadTest, setActiveLoadTest] = useState<LoadTest | null>(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([]);
  const [compareDetails, setCompareDetails] = useState<LoadTestDetail[]>([]);

  useEffect(() => {
    async function load() {
      const [modelList, engineList, options, runs] = await Promise.all([
        apiFetch<RegisteredModel[]>("/api/v1/models?limit=200"),
        apiFetch<InferenceEngine[]>("/api/v1/engines"),
        apiFetch<number[]>("/api/v1/load-tests/concurrency-options"),
        apiFetch<LoadTest[]>("/api/v1/load-tests"),
      ]);
      setModels(modelList);
      setEngines(engineList);
      setConcurrencyOptions(options);
      setPastRuns(runs);
      setIsLoaded(true);
    }
    load().catch((caught: unknown) =>
      setError(errorMessage(caught, "Could not load this page"))
    );
  }, []);

  useEffect(() => {
    if (!activeLoadTest || LOAD_TEST_TERMINAL_STATUSES.includes(activeLoadTest.status))
      return;
    let cancelled = false;

    async function poll() {
      try {
        const updated = await apiFetch<LoadTest>(
          `/api/v1/load-tests/${activeLoadTest!.id}`
        );
        if (cancelled) return;
        setActiveLoadTest(updated);
        if (!LOAD_TEST_TERMINAL_STATUSES.includes(updated.status)) {
          setTimeout(poll, POLL_INTERVAL_MS);
        } else {
          const runs = await apiFetch<LoadTest[]>("/api/v1/load-tests");
          if (!cancelled) setPastRuns(runs);
        }
      } catch {
        if (!cancelled) setTimeout(poll, POLL_INTERVAL_MS);
      }
    }

    void poll();
    return () => {
      cancelled = true;
    };
  }, [activeLoadTest?.id, activeLoadTest?.status]);

  useEffect(() => {
    let cancelled = false;

    async function loadCompare() {
      const details =
        selectedForCompare.length === 0
          ? []
          : await Promise.all(
              selectedForCompare.map((id) =>
                apiFetch<LoadTestDetail>(`/api/v1/load-tests/${id}/results`)
              )
            );
      if (!cancelled) setCompareDetails(details);
    }

    void loadCompare();
    return () => {
      cancelled = true;
    };
  }, [selectedForCompare]);

  async function handleStart(payload: LoadTestCreate) {
    setSubmitting(true);
    setError(null);
    try {
      const loadTest = await apiFetch<LoadTest>("/api/v1/load-tests", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setActiveLoadTest(loadTest);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to start load test");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCancel() {
    if (!activeLoadTest) return;
    try {
      const updated = await apiFetch<LoadTest>(
        `/api/v1/load-tests/${activeLoadTest.id}/cancel`,
        {
          method: "POST",
        }
      );
      setActiveLoadTest(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to cancel load test");
    }
  }

  function toggleCompare(id: string) {
    setSelectedForCompare((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  const mapped = activeLoadTest
    ? (STATUS_MAP[activeLoadTest.status] ?? STATUS_MAP.pending)
    : null;
  const isActiveRunning =
    activeLoadTest && !LOAD_TEST_TERMINAL_STATUSES.includes(activeLoadTest.status);

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Load Testing"
        description="Compare inference performance across concurrency levels with real, concurrent requests."
      />

      <div className="flex flex-col gap-6 px-6">
        {!isLoaded ? (
          !error && <TableRowsSkeleton />
        ) : models.length === 0 || engines.length === 0 ? (
          <EmptyState
            icon={Gauge}
            title="Nothing to load-test yet"
            description="Register at least one model and configure an inference engine before running a load test."
          />
        ) : (
          <LoadTestWizard
            models={models}
            engines={engines}
            concurrencyOptions={concurrencyOptions}
            submitting={submitting}
            onStart={handleStart}
          />
        )}

        {error && (
          <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
            {error}
          </p>
        )}

        {activeLoadTest && mapped && (
          <Card>
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle>Live progress</CardTitle>
              <div className="flex items-center gap-2">
                <StatusBadge status={mapped.status}>{mapped.label}</StatusBadge>
                {isActiveRunning && (
                  <Button variant="outline" size="sm" onClick={handleCancel}>
                    Stop safely
                  </Button>
                )}
              </div>
            </CardHeader>
            <CardContent className="flex flex-col gap-2">
              <span className="text-sm">
                Current concurrency level:{" "}
                <span className="font-semibold tabular-nums">
                  {activeLoadTest.current_concurrency ?? "—"}
                </span>{" "}
                (sweep: {activeLoadTest.concurrency_levels.join(", ")})
              </span>
              {activeLoadTest.error_message && (
                <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
                  {activeLoadTest.error_message}
                </p>
              )}
            </CardContent>
          </Card>
        )}

        {pastRuns.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Compare runs</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-2">
              <p className="text-xs text-muted-foreground">
                Select two or more completed runs to overlay their charts below.
              </p>
              <div className="flex flex-col gap-1">
                {pastRuns.map((run) => (
                  <label key={run.id} className="flex items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={selectedForCompare.includes(run.id)}
                      onChange={() => toggleCompare(run.id)}
                    />
                    <span>{run.name || run.id.slice(0, 8)}</span>
                    <StatusBadge
                      status={(STATUS_MAP[run.status] ?? STATUS_MAP.pending).status}
                    >
                      {(STATUS_MAP[run.status] ?? STATUS_MAP.pending).label}
                    </StatusBadge>
                    <span className="text-xs text-muted-foreground">
                      levels: {run.concurrency_levels.join(", ")}
                    </span>
                  </label>
                ))}
              </div>
            </CardContent>
          </Card>
        )}

        {compareDetails.length > 0 && <LoadTestCharts runs={compareDetails} />}
      </div>
    </div>
  );
}
