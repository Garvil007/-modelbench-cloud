"use client";

import { useState } from "react";
import { SpeculativeSection } from "@/components/benchmark/speculative-section";
import type { BenchmarkJobCreate, GpuDevice } from "@/lib/benchmark-types";
import { Field, Select } from "@/components/evaluation/shared";
import { NumberField } from "@/components/forms/number-field";
import { defaultTarget, RunTarget } from "@/components/forms/run-target";
import { useSpeculative } from "@/hooks/use-speculative";
import type { Workspace } from "@/hooks/use-workspace";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { DEFAULT_SPECULATIVE_SETTINGS } from "@/lib/speculative-types";

const PROMPT_DATASETS = [
  ["general", "General questions"],
  ["coding", "Coding tasks"],
  ["summarization", "Summarization"],
] as const;

const DEFAULTS = { requests: 10, concurrency: 2, inputTokens: 64, maxOutputTokens: 128 };
type Workload = Record<keyof typeof DEFAULTS, number | null>;

export function BenchmarkWizard({
  workspace,
  gpuDevices,
  submitting,
  onStart,
}: {
  workspace: Workspace;
  gpuDevices: GpuDevice[];
  submitting: boolean;
  onStart: (payload: BenchmarkJobCreate) => void;
}) {
  const [target, setTarget] = useState(() => defaultTarget(workspace));
  const [gpuDeviceId, setGpuDeviceId] = useState("");
  const [promptDataset, setPromptDataset] = useState<string>(PROMPT_DATASETS[0][0]);
  const [workload, setWorkload] = useState<Workload>(DEFAULTS);
  const [temperature, setTemperature] = useState(0.7);
  const [speculation, setSpeculation] = useState(DEFAULT_SPECULATIVE_SETTINGS);
  const speculative = useSpeculative(
    speculation,
    workspace.models.find((item) => item.id === target.modelId),
    workspace.engines.find((item) => item.id === target.engineId),
    gpuDeviceId
  );

  const { requests, concurrency, inputTokens, maxOutputTokens } = workload;
  const isValid =
    speculative.isReady && Object.values(workload).every((value) => value !== null);

  function set(key: keyof Workload) {
    return (value: number | null) =>
      setWorkload((current) => ({ ...current, [key]: value }));
  }

  function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!requests || !concurrency || !inputTokens || !maxOutputTokens) return;
    onStart({
      model_id: target.modelId,
      inference_engine_id: target.engineId,
      gpu_device_id: gpuDeviceId || null,
      hardware_configuration:
        gpuDevices.find((device) => device.id === gpuDeviceId)?.name ?? null,
      concurrency,
      input_tokens: inputTokens,
      output_tokens: maxOutputTokens,
      num_requests: requests,
      max_output_tokens: maxOutputTokens,
      temperature,
      prompt_dataset: promptDataset,
      ...(speculative.config && { speculative_decoding: speculative.config }),
    });
  }

  return (
    <form onSubmit={handleSubmit} className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>1. Model and engine</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <RunTarget
            workspace={workspace}
            {...target}
            onModelChange={(modelId) => setTarget((current) => ({ ...current, modelId }))}
            onEngineChange={(engineId) =>
              setTarget((current) => ({ ...current, engineId }))
            }
          />
          <Field
            label="Hardware label (optional)"
            htmlFor="bench-gpu"
            hint="Saved with the run. It does not choose where the engine runs."
          >
            <Select
              id="bench-gpu"
              value={gpuDeviceId}
              onChange={(event) => setGpuDeviceId(event.target.value)}
            >
              <option value="">Detected by the worker</option>
              {gpuDevices.map((device) => (
                <option key={device.id} value={device.id}>
                  {device.name}
                  {device.memory_gb ? ` (${device.memory_gb} GB)` : ""}
                  {device.is_available ? "" : " — not connected"}
                </option>
              ))}
            </Select>
          </Field>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Workload</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-4 sm:grid-cols-2">
          <div className="sm:col-span-2">
            <Field label="Prompt dataset" htmlFor="bench-dataset">
              <Select
                id="bench-dataset"
                value={promptDataset}
                onChange={(event) => setPromptDataset(event.target.value)}
              >
                {PROMPT_DATASETS.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <NumberField
            label="Requests"
            hint="At least 100 for a meaningful P99."
            initial={DEFAULTS.requests}
            min={1}
            max={1000}
            onChange={set("requests")}
          />
          <NumberField
            label="Concurrency"
            hint="Requests in progress at the same time."
            initial={DEFAULTS.concurrency}
            min={1}
            max={128}
            onChange={set("concurrency")}
          />
          <NumberField
            label="Input tokens"
            hint="Approximate prompt length."
            initial={DEFAULTS.inputTokens}
            min={1}
            max={32000}
            onChange={set("inputTokens")}
          />
          <NumberField
            label="Max output tokens"
            hint="The model may stop earlier."
            initial={DEFAULTS.maxOutputTokens}
            min={1}
            max={32000}
            onChange={set("maxOutputTokens")}
          />
          <div className="sm:col-span-2">
            <Field
              label={`Temperature: ${temperature.toFixed(2)}`}
              htmlFor="bench-temperature"
            >
              <input
                id="bench-temperature"
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                className="accent-primary"
                onChange={(event) => setTemperature(Number(event.target.value))}
              />
            </Field>
          </div>
        </CardContent>
      </Card>

      <SpeculativeSection
        settings={speculation}
        onChange={setSpeculation}
        models={workspace.models}
        speculative={speculative}
      />

      <div className="lg:col-span-2">
        <Button type="submit" disabled={submitting || !isValid}>
          {submitting ? "Starting…" : "Start benchmark"}
        </Button>
      </div>
    </form>
  );
}
