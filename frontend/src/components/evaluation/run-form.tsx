"use client";

import { useState } from "react";
import { apiFetch } from "@/lib/api-client";
import {
  runLabel,
  type EvaluationDataset,
  type EvaluationRun,
  type EvaluationRunCreate,
} from "@/lib/evaluation-types";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import type { SupportedQuantization } from "@/lib/quantization-types";
import { errorMessage, useApi } from "@/hooks/use-api";
import { ErrorNote, Field, Select } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

const SAMPLE_COUNTS = [1, 2, 3, 4, 5];

interface RunFormProps {
  models: RegisteredModel[];
  engines: InferenceEngine[];
  dataset: EvaluationDataset;
  /** Completed runs on the same dataset. */
  baselines: EvaluationRun[];
  onStarted: (run: EvaluationRun) => void;
}

export function RunForm({
  models,
  engines,
  dataset,
  baselines,
  onStarted,
}: RunFormProps) {
  const [form, setForm] = useState({
    name: "",
    modelId: models[0].id,
    engineId: engines[0].id,
    quantization: "",
    baselineId: "",
    judgeId: "",
    temperature: "0",
    maxTokens: "256",
    seed: "42",
    samples: "1",
    semantic: true,
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const engine = engines.find((e) => e.id === form.engineId) ?? engines[0];
  const { data: supported } = useApi<SupportedQuantization>(
    `/api/v1/quantization-comparisons/supported-configs?engine_type=${engine.engine_type}`
  );

  function update(changes: Partial<typeof form>) {
    setForm((current) => ({ ...current, ...changes }));
  }

  // Number("") is 0, so an empty field would silently change the settings.
  const isIncomplete = [form.temperature, form.maxTokens, form.seed].includes("");

  async function start() {
    setSubmitting(true);
    setError(null);
    const payload: EvaluationRunCreate = {
      name: form.name.trim() || null,
      model_id: form.modelId,
      inference_engine_id: form.engineId,
      dataset_id: dataset.id,
      // The list changes with the dataset, so drop a choice that is gone.
      baseline_run_id: baselines.some((b) => b.id === form.baselineId)
        ? form.baselineId
        : null,
      judge_engine_id: form.judgeId || null,
      quantization: form.quantization || null,
      temperature: Number(form.temperature),
      max_output_tokens: Number(form.maxTokens),
      seed: Number(form.seed),
      consistency_samples: Number(form.samples),
      semantic_enabled: form.semantic,
    };
    try {
      onStarted(
        await apiFetch<EvaluationRun>("/api/v1/evaluations", {
          method: "POST",
          body: JSON.stringify(payload),
        })
      );
    } catch (err) {
      setError(errorMessage(err, "Failed to start the evaluation"));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Evaluation configuration</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Field label="Model" htmlFor="run-model">
            <Select
              id="run-model"
              value={form.modelId}
              onChange={(e) => update({ modelId: e.target.value })}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field
            label="Inference engine"
            htmlFor="run-engine"
            hint="The engine decides which weights are served. Results show the model it reported."
          >
            <Select
              id="run-engine"
              value={form.engineId}
              onChange={(e) => update({ engineId: e.target.value, quantization: "" })}
            >
              {engines.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} ({e.engine_type})
                </option>
              ))}
            </Select>
          </Field>
          <Field
            label="Quantization"
            htmlFor="run-quantization"
            hint={
              engine.engine_type === "transformers"
                ? "Applied when the model loads."
                : "A label only: it must match how the server was started."
            }
          >
            <Select
              id="run-quantization"
              value={form.quantization}
              onChange={(e) => update({ quantization: e.target.value })}
            >
              <option value="">Engine default</option>
              {supported?.supported_methods.map((method) => (
                <option key={method} value={method}>
                  {method.toUpperCase()}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Compare against (baseline)" htmlFor="run-baseline">
            <Select
              id="run-baseline"
              value={form.baselineId}
              onChange={(e) => update({ baselineId: e.target.value })}
            >
              <option value="">No baseline</option>
              {baselines.map((run) => (
                <option key={run.id} value={run.id}>
                  {runLabel(run)}
                </option>
              ))}
            </Select>
          </Field>
          <Field
            label="LLM judge (optional)"
            htmlFor="run-judge"
            hint="Adds another model's opinion. It never affects pass or fail."
          >
            <Select
              id="run-judge"
              value={form.judgeId}
              onChange={(e) => update({ judgeId: e.target.value })}
            >
              <option value="">Off</option>
              {engines.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Run name (optional)" htmlFor="run-name">
            <Input
              id="run-name"
              value={form.name}
              onChange={(e) => update({ name: e.target.value })}
            />
          </Field>
        </div>

        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <Field
            label="Temperature"
            htmlFor="run-temperature"
            hint="0 is the most repeatable."
          >
            <Input
              id="run-temperature"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={form.temperature}
              onChange={(e) => update({ temperature: e.target.value })}
            />
          </Field>
          <Field label="Max output tokens" htmlFor="run-max-tokens">
            <Input
              id="run-max-tokens"
              type="number"
              min={1}
              value={form.maxTokens}
              onChange={(e) => update({ maxTokens: e.target.value })}
            />
          </Field>
          <Field label="Seed" htmlFor="run-seed">
            <Input
              id="run-seed"
              type="number"
              min={0}
              value={form.seed}
              onChange={(e) => update({ seed: e.target.value })}
            />
          </Field>
          <Field
            label="Samples per prompt"
            htmlFor="run-samples"
            hint="Use 2 or more to measure consistency."
          >
            <Select
              id="run-samples"
              value={form.samples}
              onChange={(e) => update({ samples: e.target.value })}
            >
              {SAMPLE_COUNTS.map((count) => (
                <option key={count}>{count}</option>
              ))}
            </Select>
          </Field>
        </div>

        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={form.semantic}
            onChange={(e) => update({ semantic: e.target.checked })}
          />
          Measure semantic similarity
        </label>

        {error && <ErrorNote>{error}</ErrorNote>}
        <Button onClick={start} disabled={submitting || isIncomplete} className="w-fit">
          Run {dataset.example_count} examples
        </Button>
      </CardContent>
    </Card>
  );
}
