"use client";

import { useState } from "react";
import { Field, Select } from "@/components/evaluation/shared";
import { NumberField } from "@/components/forms/number-field";
import { defaultTarget, RunTarget } from "@/components/forms/run-target";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useApi } from "@/hooks/use-api";
import type { Workspace } from "@/hooks/use-workspace";
import {
  QUANTIZATION_METHOD_LABELS,
  type QuantizationComparisonCreate,
  type QuantizationMethod,
  type SupportedQuantization,
} from "@/lib/quantization-types";

const ALL_METHODS = Object.keys(QUANTIZATION_METHOD_LABELS) as QuantizationMethod[];
const DEFAULT_METHODS: QuantizationMethod[] = ["fp16", "int8"];
const DEFAULTS = { requests: 5, inputTokens: 128, maxOutputTokens: 128 };
type Workload = Record<keyof typeof DEFAULTS, number | null>;

export function QuantizationForm({
  workspace,
  submitting,
  onStart,
}: {
  workspace: Workspace;
  submitting: boolean;
  onStart: (payload: QuantizationComparisonCreate) => void;
}) {
  const [target, setTarget] = useState(() => defaultTarget(workspace));
  const [chosen, setChosen] = useState(DEFAULT_METHODS);
  const [baselineChoice, setBaselineChoice] = useState<QuantizationMethod>("fp16");
  const [workload, setWorkload] = useState<Workload>(DEFAULTS);

  const engineType = workspace.engines.find(
    (engine) => engine.id === target.engineId
  )?.engine_type;
  const { data: supported } = useApi<SupportedQuantization>(
    engineType
      ? `/api/v1/quantization-comparisons/supported-configs?engine_type=${engineType}`
      : null
  );
  const isSupported = (method: QuantizationMethod) =>
    supported?.supported_methods.includes(method) ?? true;
  const methods = chosen.filter(isSupported);
  const baseline = methods.includes(baselineChoice) ? baselineChoice : methods[0];
  const { requests, inputTokens, maxOutputTokens } = workload;
  const isValid =
    methods.length > 0 && Object.values(workload).every((value) => value !== null);

  function set(key: keyof Workload) {
    return (value: number | null) =>
      setWorkload((current) => ({ ...current, [key]: value }));
  }

  function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!requests || !inputTokens || !maxOutputTokens) return;
    onStart({
      model_id: target.modelId,
      inference_engine_id: target.engineId,
      quantization_methods: methods,
      baseline_quantization: baseline,
      input_tokens: inputTokens,
      output_tokens: maxOutputTokens,
      num_requests: requests,
      run_quality_eval: true,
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
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Methods and workload</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <fieldset className="flex flex-col gap-1.5">
            <legend className="mb-1.5 text-sm font-medium">Methods to compare</legend>
            <div className="flex flex-wrap gap-x-4 gap-y-2">
              {ALL_METHODS.map((method) => (
                <label
                  key={method}
                  className={`flex items-center gap-1.5 text-sm ${isSupported(method) ? "" : "text-muted-foreground line-through"}`}
                >
                  <input
                    type="checkbox"
                    className="accent-primary"
                    disabled={!isSupported(method)}
                    checked={methods.includes(method)}
                    onChange={() =>
                      setChosen((current) =>
                        current.includes(method)
                          ? current.filter((item) => item !== method)
                          : [...current, method]
                      )
                    }
                  />
                  {QUANTIZATION_METHOD_LABELS[method]}
                </label>
              ))}
            </div>
            {supported?.notes && (
              <p className="text-xs text-muted-foreground">{supported.notes}</p>
            )}
          </fieldset>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field
              label="Baseline"
              htmlFor="quantization-baseline"
              hint="The other methods are compared with this one."
            >
              <Select
                id="quantization-baseline"
                value={baseline ?? ""}
                disabled={methods.length === 0}
                onChange={(event) =>
                  setBaselineChoice(event.target.value as QuantizationMethod)
                }
              >
                {methods.map((method) => (
                  <option key={method} value={method}>
                    {QUANTIZATION_METHOD_LABELS[method]}
                  </option>
                ))}
              </Select>
            </Field>
            <NumberField
              label="Requests per method"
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
          {submitting ? "Starting…" : "Run comparison"}
        </Button>
      </div>
    </form>
  );
}
