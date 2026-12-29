"use client";

import { useEffect, useState } from "react";
import { Layers } from "lucide-react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type {
  QuantizationComparison,
  QuantizationComparisonCreate,
  QuantizationComparisonDetail,
  QuantizationMethod,
  SupportedQuantization,
} from "@/lib/quantization-types";
import {
  QUANTIZATION_METHOD_LABELS,
  QUANTIZATION_TERMINAL_STATUSES,
} from "@/lib/quantization-types";
import { PageHeader } from "@/components/layout/page-header";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { EmptyState } from "@/components/data-display/empty-state";
import { StatusBadge } from "@/components/data-display/status-badge";
import { EngineOptions, defaultEngineId } from "@/components/data-display/engine-options";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { QuantizationCharts } from "@/components/quantization/quantization-charts";

const POLL_INTERVAL_MS = 1500;
const ALL_METHODS = Object.keys(QUANTIZATION_METHOD_LABELS) as QuantizationMethod[];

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

function fmt(value: number | null, digits = 1, suffix = ""): string {
  return value == null ? "—" : `${value.toFixed(digits)}${suffix}`;
}

function fmtPct(value: number | null): string {
  if (value == null) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(1)}%`;
}

export default function QuantizationPage() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [engines, setEngines] = useState<InferenceEngine[]>([]);
  const [pastRuns, setPastRuns] = useState<QuantizationComparison[]>([]);
  const [active, setActive] = useState<QuantizationComparison | null>(null);
  const [detail, setDetail] = useState<QuantizationComparisonDetail | null>(null);
  const [isLoaded, setIsLoaded] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [modelId, setModelId] = useState("");
  const [engineId, setEngineId] = useState("");
  const [selectedMethods, setSelectedMethods] = useState<QuantizationMethod[]>([
    "fp16",
    "int8",
  ]);
  const [baseline, setBaseline] = useState<QuantizationMethod>("fp16");
  const [inputTokens, setInputTokens] = useState(128);
  const [outputTokens, setOutputTokens] = useState(128);
  const [numRequests, setNumRequests] = useState(5);
  const [supported, setSupported] = useState<SupportedQuantization | null>(null);

  useEffect(() => {
    async function load() {
      const [modelList, engineList, runs] = await Promise.all([
        apiFetch<RegisteredModel[]>("/api/v1/models?limit=200"),
        apiFetch<InferenceEngine[]>("/api/v1/engines"),
        apiFetch<QuantizationComparison[]>("/api/v1/quantization-comparisons"),
      ]);
      setModels(modelList);
      setEngines(engineList);
      setPastRuns(runs);
      setEngineId(defaultEngineId(engineList));
      if (modelList.length > 0) setModelId(modelList[0].id);
      setIsLoaded(true);
    }
    load().catch((caught: unknown) =>
      setError(errorMessage(caught, "Could not load this page"))
    );
  }, []);

  useEffect(() => {
    if (!engineId) return;
    const engine = engines.find((e) => e.id === engineId);
    if (!engine) return;
    apiFetch<SupportedQuantization>(
      `/api/v1/quantization-comparisons/supported-configs?engine_type=${engine.engine_type}`
    )
      .then(setSupported)
      .catch(() => setSupported(null));
  }, [engineId, engines]);

  useEffect(() => {
    if (!active || QUANTIZATION_TERMINAL_STATUSES.includes(active.status)) return;
    let cancelled = false;

    async function poll() {
      try {
        const updated = await apiFetch<QuantizationComparison>(
          `/api/v1/quantization-comparisons/${active!.id}`
        );
        if (cancelled) return;
        setActive(updated);
        if (!QUANTIZATION_TERMINAL_STATUSES.includes(updated.status)) {
          setTimeout(poll, POLL_INTERVAL_MS);
        } else {
          const [runs, fullDetail] = await Promise.all([
            apiFetch<QuantizationComparison[]>("/api/v1/quantization-comparisons"),
            apiFetch<QuantizationComparisonDetail>(
              `/api/v1/quantization-comparisons/${updated.id}/results`
            ),
          ]);
          if (!cancelled) {
            setPastRuns(runs);
            setDetail(fullDetail);
          }
        }
      } catch {
        if (!cancelled) setTimeout(poll, POLL_INTERVAL_MS);
      }
    }

    void poll();
    return () => {
      cancelled = true;
    };
  }, [active?.id, active?.status]);

  function toggleMethod(method: QuantizationMethod) {
    setSelectedMethods((prev) =>
      prev.includes(method) ? prev.filter((m) => m !== method) : [...prev, method]
    );
  }

  async function handleStart() {
    if (!modelId || !engineId || selectedMethods.length === 0) return;
    setSubmitting(true);
    setError(null);
    setDetail(null);
    try {
      const payload: QuantizationComparisonCreate = {
        model_id: modelId,
        inference_engine_id: engineId,
        quantization_methods: selectedMethods,
        baseline_quantization: selectedMethods.includes(baseline)
          ? baseline
          : selectedMethods[0],
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        num_requests: numRequests,
        run_quality_eval: true,
      };
      const comparison = await apiFetch<QuantizationComparison>(
        "/api/v1/quantization-comparisons",
        {
          method: "POST",
          body: JSON.stringify(payload),
        }
      );
      setActive(comparison);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to start comparison");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleCancel() {
    if (!active) return;
    try {
      const updated = await apiFetch<QuantizationComparison>(
        `/api/v1/quantization-comparisons/${active.id}/cancel`,
        { method: "POST" }
      );
      setActive(updated);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to cancel comparison");
    }
  }

  async function viewRun(run: QuantizationComparison) {
    setActive(run);
    try {
      const fullDetail = await apiFetch<QuantizationComparisonDetail>(
        `/api/v1/quantization-comparisons/${run.id}/results`
      );
      setDetail(fullDetail);
    } catch {
      setDetail(null);
    }
  }

  const mapped = active ? (STATUS_MAP[active.status] ?? STATUS_MAP.pending) : null;
  const isActiveRunning =
    active && !QUANTIZATION_TERMINAL_STATUSES.includes(active.status);

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Quantization & Model Optimization"
        description="Compare how precision and quantization configurations affect inference performance and memory, against a chosen baseline."
      />

      <div className="flex flex-col gap-6 px-6">
        {!isLoaded ? (
          !error && <TableRowsSkeleton />
        ) : models.length === 0 || engines.length === 0 ? (
          <EmptyState
            icon={Layers}
            title="Nothing to compare yet"
            description="Register at least one model and configure an inference engine before running a quantization comparison."
          />
        ) : (
          <Card>
            <CardHeader>
              <CardTitle>Configure comparison</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="flex flex-col gap-1.5">
                  <Label>Model</Label>
                  <select
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                    value={modelId}
                    onChange={(e) => setModelId(e.target.value)}
                  >
                    {models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label>Inference engine</Label>
                  <select
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                    value={engineId}
                    onChange={(e) => setEngineId(e.target.value)}
                  >
                    <EngineOptions engines={engines} />
                  </select>
                </div>
              </div>

              <div className="flex flex-col gap-1.5">
                <Label>Quantization methods to compare</Label>
                <div className="flex flex-wrap gap-3">
                  {ALL_METHODS.map((method) => {
                    const isSupported =
                      supported?.supported_methods.includes(method) ?? true;
                    return (
                      <label
                        key={method}
                        className={`flex items-center gap-1.5 text-sm ${!isSupported ? "opacity-40" : ""}`}
                        title={!isSupported ? "Not supported by this engine" : undefined}
                      >
                        <input
                          type="checkbox"
                          disabled={!isSupported}
                          checked={selectedMethods.includes(method)}
                          onChange={() => toggleMethod(method)}
                        />
                        {QUANTIZATION_METHOD_LABELS[method]}
                      </label>
                    );
                  })}
                </div>
                {supported?.notes && (
                  <p className="text-xs text-muted-foreground">{supported.notes}</p>
                )}
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
                <div className="flex flex-col gap-1.5">
                  <Label>Baseline</Label>
                  <select
                    className="h-9 rounded-md border bg-background px-3 text-sm"
                    value={baseline}
                    onChange={(e) => setBaseline(e.target.value as QuantizationMethod)}
                  >
                    {selectedMethods.map((m) => (
                      <option key={m} value={m}>
                        {QUANTIZATION_METHOD_LABELS[m]}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label>Input tokens</Label>
                  <Input
                    type="number"
                    value={inputTokens}
                    onChange={(e) => setInputTokens(Number(e.target.value))}
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label>Output tokens</Label>
                  <Input
                    type="number"
                    value={outputTokens}
                    onChange={(e) => setOutputTokens(Number(e.target.value))}
                  />
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label>Requests per method</Label>
                  <Input
                    type="number"
                    value={numRequests}
                    onChange={(e) => setNumRequests(Number(e.target.value))}
                  />
                </div>
              </div>

              <Button
                onClick={handleStart}
                disabled={submitting || selectedMethods.length === 0}
                className="w-fit"
              >
                Run comparison
              </Button>
            </CardContent>
          </Card>
        )}

        {error && (
          <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
            {error}
          </p>
        )}

        {active && mapped && (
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
                Currently running:{" "}
                <span className="font-semibold">
                  {active.current_quantization
                    ? (QUANTIZATION_METHOD_LABELS[
                        active.current_quantization as QuantizationMethod
                      ] ?? active.current_quantization)
                    : "—"}
                </span>{" "}
                (sweep: {active.quantization_methods.join(", ")})
              </span>
              {active.error_message && (
                <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
                  {active.error_message}
                </p>
              )}
            </CardContent>
          </Card>
        )}

        {pastRuns.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle>Past comparisons</CardTitle>
            </CardHeader>
            <CardContent className="flex flex-col gap-1">
              {pastRuns.map((run) => (
                <button
                  key={run.id}
                  onClick={() => void viewRun(run)}
                  className="flex items-center gap-2 rounded-md p-1.5 text-left text-sm hover:bg-muted"
                >
                  <span>{run.name || run.id.slice(0, 8)}</span>
                  <StatusBadge
                    status={(STATUS_MAP[run.status] ?? STATUS_MAP.pending).status}
                  >
                    {(STATUS_MAP[run.status] ?? STATUS_MAP.pending).label}
                  </StatusBadge>
                  <span className="text-xs text-muted-foreground">
                    methods: {run.quantization_methods.join(", ")}
                  </span>
                </button>
              ))}
            </CardContent>
          </Card>
        )}

        {detail && (
          <Card>
            <CardHeader>
              <CardTitle>
                Comparison table (vs. baseline{" "}
                {detail.comparison.baseline_quantization.toUpperCase()})
              </CardTitle>
            </CardHeader>
            <CardContent className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b text-left text-xs text-muted-foreground">
                    <th className="py-1.5 pr-3">Method</th>
                    <th className="py-1.5 pr-3">Status</th>
                    <th className="py-1.5 pr-3">Load time (s)</th>
                    <th className="py-1.5 pr-3">Peak mem (MB)</th>
                    <th className="py-1.5 pr-3">Disk (GB)</th>
                    <th className="py-1.5 pr-3">Throughput (tok/s)</th>
                    <th className="py-1.5 pr-3">P95 latency (ms)</th>
                    <th className="py-1.5 pr-3">TTFT avg (ms)</th>
                    <th className="py-1.5 pr-3">Quality</th>
                  </tr>
                </thead>
                <tbody>
                  {detail.comparison_table.map((row) => (
                    <tr key={row.quantization} className="border-b last:border-0">
                      <td className="py-1.5 pr-3 font-medium">
                        {QUANTIZATION_METHOD_LABELS[
                          row.quantization as QuantizationMethod
                        ] ?? row.quantization}
                        {row.is_baseline && (
                          <span className="ml-1.5 text-xs text-muted-foreground">
                            (baseline)
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 pr-3">
                        {row.supported ? (
                          "OK"
                        ) : (
                          <span
                            title={row.skip_reason ?? undefined}
                            className="text-destructive"
                          >
                            Unsupported
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.model_load_time_seconds, 2)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.model_load_time_seconds)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.peak_gpu_memory_mb, 0)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.peak_gpu_memory_mb)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.model_size_disk_gb, 2)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.model_size_disk_gb)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.throughput_tokens_per_sec, 1)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.throughput_tokens_per_sec)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.latency_p95_ms, 0)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.latency_p95_ms)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {fmt(row.ttft_avg_ms, 0)}{" "}
                        <span className="text-xs text-muted-foreground">
                          {fmtPct(row.pct_vs_baseline.ttft_avg_ms)}
                        </span>
                      </td>
                      <td className="py-1.5 pr-3">
                        {row.quality_score == null
                          ? "—"
                          : `${(row.quality_score * 100).toFixed(0)}%`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </CardContent>
          </Card>
        )}

        {detail && <QuantizationCharts rows={detail.comparison_table} />}
      </div>
    </div>
  );
}
