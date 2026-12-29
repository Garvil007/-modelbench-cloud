"use client";

import { useMemo, useState } from "react";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type { BenchmarkJobCreate, GpuDevice } from "@/lib/benchmark-types";
import { EngineOptions, defaultEngineId } from "@/components/data-display/engine-options";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const selectClassName =
  "h-8 w-full rounded-lg border border-input bg-transparent px-2.5 py-1 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 dark:bg-input/30";

const PROMPT_DATASETS = ["general", "coding", "summarization"];

// Rough, clearly-labeled estimate only -- never presented as a measured
// result. Assumes an illustrative per-token generation cost to give the
// user a sense of scale before committing to a run.
const ASSUMED_MS_PER_OUTPUT_TOKEN = 20;
const ASSUMED_REQUEST_OVERHEAD_MS = 150;

interface BenchmarkWizardProps {
  models: RegisteredModel[];
  engines: InferenceEngine[];
  gpuDevices: GpuDevice[];
  submitting: boolean;
  onStart: (payload: BenchmarkJobCreate) => void;
}

export function BenchmarkWizard({
  models,
  engines,
  gpuDevices,
  submitting,
  onStart,
}: BenchmarkWizardProps) {
  const [modelId, setModelId] = useState(models[0]?.id ?? "");
  const [engineId, setEngineId] = useState(defaultEngineId(engines));
  const [gpuDeviceId, setGpuDeviceId] = useState("");
  const [promptDataset, setPromptDataset] = useState(PROMPT_DATASETS[0]);
  const [numRequests, setNumRequests] = useState(10);
  const [inputTokens, setInputTokens] = useState(64);
  const [outputTokens, setOutputTokens] = useState(128);
  const [concurrency, setConcurrency] = useState(2);
  const [temperature, setTemperature] = useState(0.7);
  const [maxOutputTokens, setMaxOutputTokens] = useState(128);

  const selectedModel = models.find((m) => m.id === modelId);
  const selectedEngine = engines.find((e) => e.id === engineId);
  const selectedGpu = gpuDevices.find((g) => g.id === gpuDeviceId);

  const estimate = useMemo(() => {
    const batches = Math.ceil(numRequests / Math.max(1, concurrency));
    const perRequestMs = ASSUMED_REQUEST_OVERHEAD_MS + maxOutputTokens * ASSUMED_MS_PER_OUTPUT_TOKEN;
    return (batches * perRequestMs) / 1000;
  }, [numRequests, concurrency, maxOutputTokens]);

  function handleStart() {
    if (!modelId || !engineId) return;
    onStart({
      model_id: modelId,
      inference_engine_id: engineId,
      gpu_device_id: gpuDeviceId || null,
      hardware_configuration: selectedGpu?.name ?? null,
      concurrency,
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      num_requests: numRequests,
      max_output_tokens: maxOutputTokens,
      temperature,
      prompt_dataset: promptDataset,
    });
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>1. Model &amp; engine</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="bench-model">Model</Label>
            <select
              id="bench-model"
              className={selectClassName}
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
            >
              {models.length === 0 && <option value="">No registered models</option>}
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="bench-engine">Inference engine</Label>
            <select
              id="bench-engine"
              className={selectClassName}
              value={engineId}
              onChange={(e) => setEngineId(e.target.value)}
            >
              {engines.length === 0 && <option value="">No engines configured</option>}
              <EngineOptions engines={engines} />
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="bench-gpu">Hardware (optional)</Label>
            <select
              id="bench-gpu"
              className={selectClassName}
              value={gpuDeviceId}
              onChange={(e) => setGpuDeviceId(e.target.value)}
            >
              <option value="">No GPU device recorded</option>
              {gpuDevices.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.name} {g.memory_gb ? `(${g.memory_gb} GB)` : ""}
                  {g.is_available ? "" : " — not connected"}
                </option>
              ))}
            </select>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Workload</CardTitle>
        </CardHeader>
        <CardContent className="grid grid-cols-2 gap-3">
          <div className="col-span-2 flex flex-col gap-1.5">
            <Label htmlFor="bench-dataset">Prompt dataset</Label>
            <select
              id="bench-dataset"
              className={selectClassName}
              value={promptDataset}
              onChange={(e) => setPromptDataset(e.target.value)}
            >
              {PROMPT_DATASETS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <Field label="Number of requests" value={numRequests} onChange={setNumRequests} min={1} max={1000} />
          <Field label="Concurrency" value={concurrency} onChange={setConcurrency} min={1} max={128} />
          <Field label="Input token length" value={inputTokens} onChange={setInputTokens} min={1} max={32000} />
          <Field label="Output token length" value={outputTokens} onChange={setOutputTokens} min={1} max={32000} />
          <Field
            label="Max output tokens"
            value={maxOutputTokens}
            onChange={setMaxOutputTokens}
            min={1}
            max={32000}
          />
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="bench-temp">Temperature: {temperature.toFixed(2)}</Label>
            <input
              id="bench-temp"
              type="range"
              min={0}
              max={2}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>
        </CardContent>
      </Card>

      <Card className="lg:col-span-2">
        <CardHeader>
          <CardTitle>3. Review &amp; estimate</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-4">
            <SummaryItem label="Model" value={selectedModel?.name ?? "—"} />
            <SummaryItem label="Engine" value={selectedEngine?.name ?? "—"} />
            <SummaryItem label="Hardware" value={selectedGpu?.name ?? "Not recorded"} />
            <SummaryItem label="Requests x concurrency" value={`${numRequests} @ ${concurrency}`} />
          </dl>
          <p className="text-xs text-muted-foreground">
            Estimated execution time: ~{estimate.toFixed(1)}s. This is an approximation based on a
            generic per-token assumption, not a measurement -- actual results depend on the real
            engine and hardware.
          </p>
          <div>
            <Button onClick={handleStart} disabled={submitting || !modelId || !engineId}>
              {submitting ? "Starting..." : "Start benchmark"}
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  min,
  max,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label>{label}</Label>
      <Input
        type="number"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

function SummaryItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="truncate font-medium">{value}</dd>
    </div>
  );
}
