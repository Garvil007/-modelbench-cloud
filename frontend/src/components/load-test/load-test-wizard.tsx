"use client";

import { useState } from "react";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type { LoadTestCreate } from "@/lib/load-test-types";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

const selectClassName =
  "h-8 w-full rounded-lg border border-input bg-transparent px-2.5 py-1 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 dark:bg-input/30";

interface LoadTestWizardProps {
  models: RegisteredModel[];
  engines: InferenceEngine[];
  concurrencyOptions: number[];
  submitting: boolean;
  onStart: (payload: LoadTestCreate) => void;
}

export function LoadTestWizard({
  models,
  engines,
  concurrencyOptions,
  submitting,
  onStart,
}: LoadTestWizardProps) {
  const [modelId, setModelId] = useState(models[0]?.id ?? "");
  const [engineId, setEngineId] = useState(engines[0]?.id ?? "");
  const [name, setName] = useState("");
  const [selectedLevels, setSelectedLevels] = useState<number[]>(concurrencyOptions.slice(0, 4));
  const [numRequests, setNumRequests] = useState(10);
  const [inputTokens, setInputTokens] = useState(64);
  const [outputTokens, setOutputTokens] = useState(128);

  function toggleLevel(level: number) {
    setSelectedLevels((prev) =>
      prev.includes(level) ? prev.filter((l) => l !== level) : [...prev, level].sort((a, b) => a - b)
    );
  }

  function handleStart() {
    if (!modelId || !engineId || selectedLevels.length === 0) return;
    onStart({
      model_id: modelId,
      inference_engine_id: engineId,
      name: name || null,
      concurrency_levels: selectedLevels,
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      num_requests: numRequests,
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
            <Label htmlFor="lt-name">Run name (optional)</Label>
            <Input
              id="lt-name"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. vLLM concurrency sweep"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="lt-model">Model</Label>
            <select
              id="lt-model"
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
            <Label htmlFor="lt-engine">Inference engine</Label>
            <select
              id="lt-engine"
              className={selectClassName}
              value={engineId}
              onChange={(e) => setEngineId(e.target.value)}
            >
              {engines.length === 0 && <option value="">No engines configured</option>}
              {engines.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} ({e.engine_type})
                </option>
              ))}
            </select>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Concurrency sweep</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <Label>Concurrency levels to compare</Label>
            <p className="text-xs text-muted-foreground">
              Capped to what this machine can reasonably schedule client-side.
            </p>
            <div className="flex flex-wrap gap-2 pt-1">
              {concurrencyOptions.map((level) => (
                <button
                  key={level}
                  type="button"
                  onClick={() => toggleLevel(level)}
                  className={`rounded-md border px-2.5 py-1 text-sm transition-colors ${
                    selectedLevels.includes(level)
                      ? "border-primary bg-primary text-primary-foreground"
                      : "border-input bg-transparent"
                  }`}
                >
                  {level}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <Field label="Requests / level" value={numRequests} onChange={setNumRequests} min={1} max={1000} />
            <Field label="Input tokens" value={inputTokens} onChange={setInputTokens} min={1} max={32000} />
            <Field label="Output tokens" value={outputTokens} onChange={setOutputTokens} min={1} max={32000} />
          </div>
        </CardContent>
      </Card>

      <Card className="lg:col-span-2">
        <CardContent className="flex flex-col gap-3 pt-6">
          <p className="text-xs text-muted-foreground">
            Runs the same workload at each selected concurrency level in turn, one real benchmark
            per level, so throughput/latency/error-rate are directly comparable across them.
          </p>
          <div>
            <Button
              onClick={handleStart}
              disabled={submitting || !modelId || !engineId || selectedLevels.length === 0}
            >
              {submitting ? "Starting..." : "Start load test"}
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
