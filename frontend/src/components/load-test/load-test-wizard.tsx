"use client";

import { useState } from "react";
import { Field } from "@/components/evaluation/shared";
import { NumberField } from "@/components/forms/number-field";
import { defaultTarget, RunTarget } from "@/components/forms/run-target";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import type { Workspace } from "@/hooks/use-workspace";
import type { LoadTestCreate } from "@/lib/load-test-types";

const DEFAULTS = { requests: 10, inputTokens: 64, maxOutputTokens: 128 };
type Workload = Record<keyof typeof DEFAULTS, number | null>;
const DEFAULT_LEVEL_COUNT = 4;

export function LoadTestWizard({
  workspace,
  concurrencyOptions,
  submitting,
  onStart,
}: {
  workspace: Workspace;
  concurrencyOptions: number[];
  submitting: boolean;
  onStart: (payload: LoadTestCreate) => void;
}) {
  const [target, setTarget] = useState(() => defaultTarget(workspace));
  const [name, setName] = useState("");
  const [levels, setLevels] = useState(concurrencyOptions.slice(0, DEFAULT_LEVEL_COUNT));
  const [workload, setWorkload] = useState<Workload>(DEFAULTS);

  const { requests, inputTokens, maxOutputTokens } = workload;
  const isValid =
    levels.length > 0 && Object.values(workload).every((value) => value !== null);
  const hasIdleSlots = requests !== null && levels.some((level) => level > requests);

  function set(key: keyof Workload) {
    return (value: number | null) =>
      setWorkload((current) => ({ ...current, [key]: value }));
  }

  function toggleLevel(level: number) {
    setLevels((current) =>
      current.includes(level)
        ? current.filter((item) => item !== level)
        : [...current, level].sort((a, b) => a - b)
    );
  }

  function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!requests || !inputTokens || !maxOutputTokens) return;
    onStart({
      model_id: target.modelId,
      inference_engine_id: target.engineId,
      name: name.trim() || null,
      concurrency_levels: levels,
      input_tokens: inputTokens,
      output_tokens: maxOutputTokens,
      num_requests: requests,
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
          <Field label="Run name (optional)" htmlFor="load-name">
            <Input
              id="load-name"
              value={name}
              maxLength={255}
              placeholder="e.g. vLLM concurrency sweep"
              onChange={(event) => setName(event.target.value)}
            />
          </Field>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Workload</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <fieldset className="flex flex-col gap-1.5">
            <legend className="mb-1.5 text-sm font-medium">Concurrency levels</legend>
            <div className="flex flex-wrap gap-2">
              {concurrencyOptions.map((level) => (
                <Button
                  key={level}
                  type="button"
                  size="sm"
                  variant={levels.includes(level) ? "default" : "outline"}
                  aria-pressed={levels.includes(level)}
                  onClick={() => toggleLevel(level)}
                >
                  {level}
                </Button>
              ))}
            </div>
            <p className="text-xs text-muted-foreground">
              The same workload runs once per level, one level after the other.
            </p>
          </fieldset>
          <div className="grid gap-4 sm:grid-cols-3">
            <NumberField
              label="Requests per level"
              hint={
                hasIdleSlots
                  ? "Fewer requests than the highest level: it is never fully used."
                  : undefined
              }
              initial={DEFAULTS.requests}
              min={1}
              max={1000}
              onChange={set("requests")}
            />
            <NumberField
              label="Input tokens"
              initial={DEFAULTS.inputTokens}
              min={1}
              max={32000}
              onChange={set("inputTokens")}
            />
            <NumberField
              label="Max output tokens"
              initial={DEFAULTS.maxOutputTokens}
              min={1}
              max={32000}
              onChange={set("maxOutputTokens")}
            />
          </div>
        </CardContent>
      </Card>

      <div className="lg:col-span-2">
        <Button type="submit" disabled={submitting || !isValid}>
          {submitting ? "Starting…" : "Start load test"}
        </Button>
      </div>
    </form>
  );
}
