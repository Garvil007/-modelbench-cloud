"use client";

import { useId } from "react";
import { StatusBadge } from "@/components/data-display/status-badge";
import { ErrorNote, Field, Select } from "@/components/evaluation/shared";
import { NumberField } from "@/components/forms/number-field";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import type { Speculative } from "@/hooks/use-speculative";
import type { RegisteredModel } from "@/lib/huggingface-types";
import {
  DEFAULT_SPECULATIVE_TOKENS,
  MAX_SPECULATIVE_TOKENS,
  SPECULATIVE_METHOD_LABELS,
  type CompatibilityStatus,
  type SpeculativeDetection,
  type SpeculativeMethod,
  type SpeculativeSettings,
} from "@/lib/speculative-types";

const STATUS = {
  supported: { badge: "success", label: "Supported" },
  unverified: { badge: "warning", label: "Not certain" },
  unsupported: { badge: "error", label: "Not supported" },
} as const satisfies Record<CompatibilityStatus, unknown>;

interface SectionProps {
  settings: SpeculativeSettings;
  onChange: (settings: SpeculativeSettings) => void;
  models: RegisteredModel[];
  speculative: Speculative;
}

export function SpeculativeSection(props: SectionProps) {
  const { settings, onChange } = props;
  return (
    <Card className="lg:col-span-2">
      <CardHeader>
        <CardTitle>3. Speculative Decoding (optional)</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            className="accent-primary"
            checked={settings.isEnabled}
            onChange={(event) =>
              onChange({ ...settings, isEnabled: event.target.checked })
            }
          />
          The server of this engine runs speculative decoding
        </label>
        <p className="text-xs text-muted-foreground">
          It is fixed when the server starts. Describe it here: the worker compares this
          with the server and measures nothing if they differ.
        </p>
        {settings.isEnabled && <SpeculativeFields {...props} />}
      </CardContent>
    </Card>
  );
}

function SpeculativeFields({ settings, onChange, models, speculative }: SectionProps) {
  const id = useId();
  const { capability, check, detection, error } = speculative;

  function set<Key extends keyof SpeculativeSettings>(key: Key) {
    return (value: SpeculativeSettings[Key]) => onChange({ ...settings, [key]: value });
  }

  // Without a single method there is nothing to fill in.
  if (capability && !capability.is_supported)
    return (
      <div className="flex flex-col items-start gap-2">
        <StatusBadge status="error">Not supported by this engine</StatusBadge>
        <ErrorNote>{capability.notes}</ErrorNote>
      </div>
    );

  return (
    <>
      <datalist id={`${id}-models`}>
        {models.map((model) =>
          model.hf_model_id ? <option key={model.id} value={model.hf_model_id} /> : null
        )}
      </datalist>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <Field label="Method" htmlFor={`${id}-method`}>
          <Select
            id={`${id}-method`}
            value={settings.method}
            onChange={(event) => set("method")(event.target.value as SpeculativeMethod)}
          >
            {(Object.keys(SPECULATIVE_METHOD_LABELS) as SpeculativeMethod[]).map(
              (method) => {
                const status = capability?.methods.find(
                  (item) => item.method === method
                )?.status;
                return (
                  <option key={method} value={method}>
                    {SPECULATIVE_METHOD_LABELS[method]}
                    {status === "unsupported" ? " — not supported" : ""}
                  </option>
                );
              }
            )}
          </Select>
        </Field>
        <TextField
          label="Target model"
          hint="Empty: the model that the engine runs."
          value={settings.targetModel}
          list={`${id}-models`}
          onChange={set("targetModel")}
        />
        <TextField
          label="Draft model"
          hint="The name or path that the server was started with."
          value={settings.draftModel}
          list={`${id}-models`}
          onChange={set("draftModel")}
        />
        <NumberField
          label="Speculative tokens"
          hint="Tokens the draft proposes per step."
          initial={settings.tokens ?? DEFAULT_SPECULATIVE_TOKENS}
          min={1}
          max={MAX_SPECULATIVE_TOKENS}
          onChange={set("tokens")}
        />
        <TextField
          label="Target revision (optional)"
          value={settings.targetRevision}
          onChange={set("targetRevision")}
        />
        <TextField
          label="Draft revision (optional)"
          value={settings.draftRevision}
          onChange={set("draftRevision")}
        />
        {capability?.options.map((option) => (
          <TextField
            key={option.name}
            label={`${option.label} (optional)`}
            hint={option.hint}
            type="number"
            min={option.min}
            max={option.max}
            value={settings.options[option.name] ?? ""}
            onChange={(value) =>
              set("options")({ ...settings.options, [option.name]: value })
            }
          />
        ))}
        <TextField
          label="GPU memory needed, in GB (optional)"
          hint="Compared with the hardware label chosen above."
          type="number"
          min={1}
          value={settings.minGpuMemory}
          onChange={set("minGpuMemory")}
        />
      </div>

      <div
        role="status"
        aria-label="Compatibility"
        className="flex flex-col items-start gap-2 text-sm"
      >
        {!check && !error && (
          <p className="text-muted-foreground">
            {speculative.hasTarget ? "Checking…" : "Choose a model and an engine first."}
          </p>
        )}
        {check && (
          <StatusBadge status={STATUS[check.compatibility].badge}>
            {STATUS[check.compatibility].label}
            {capability?.engine_version
              ? ` (version ${capability.engine_version})`
              : ", version of the server unknown"}
          </StatusBadge>
        )}
        {check && check.issues.length > 0 && (
          <ul className="list-disc rounded-lg bg-destructive/10 p-2.5 pl-7 text-destructive">
            {check.issues.map((issue) => (
              <li key={issue.message}>{issue.message}</li>
            ))}
          </ul>
        )}
        {check?.notes.map((note) => (
          <p key={note}>{note}</p>
        ))}
        {check?.launch_command && (
          <div className="flex w-full min-w-0 flex-col gap-1">
            <span className="text-xs text-muted-foreground">
              A server with these settings starts with
            </span>
            <pre className="overflow-x-auto rounded-md bg-muted/50 p-2.5 text-xs">
              {check.launch_command}
            </pre>
          </div>
        )}
      </div>
      {error && <ErrorNote>{error}</ErrorNote>}

      <div className="flex flex-col items-start gap-2 text-sm">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={speculative.isDetecting || !speculative.hasTarget}
          onClick={() => void speculative.detect()}
        >
          {speculative.isDetecting ? "Asking the server…" : "Check the running server"}
        </Button>
        {detection && <Detection detection={detection} />}
      </div>
      {capability && (
        <p className="text-xs text-muted-foreground">
          {capability.notes} {capability.hardware} Checked releases:{" "}
          {capability.checked_versions.join(", ")}.
        </p>
      )}
    </>
  );
}

function TextField({
  label,
  hint,
  onChange,
  ...input
}: {
  label: string;
  hint?: string;
  value: string;
  onChange: (value: string) => void;
  type?: "number";
  min?: number;
  max?: number;
  list?: string;
}) {
  const id = useId();
  return (
    <Field label={label} htmlFor={id} hint={hint}>
      <Input
        id={id}
        autoComplete="off"
        {...input}
        onChange={(event) => onChange(event.target.value)}
      />
    </Field>
  );
}

function Detection({ detection }: { detection: SpeculativeDetection }) {
  const { is_active: isActive } = detection;
  const facts = [
    detection.engine_version && `version ${detection.engine_version}`,
    isActive && `method ${detection.method ?? "not reported"}`,
    isActive && `draft model ${detection.draft_model ?? "not reported"}`,
    isActive && `${detection.num_speculative_tokens ?? "unknown number of"} tokens`,
  ].filter(Boolean);
  return (
    <>
      <StatusBadge
        status={isActive ? "success" : isActive === null ? "warning" : "error"}
      >
        {isActive
          ? "Speculative decoding is on"
          : isActive === null
            ? "The server could not be verified"
            : "The server runs without speculative decoding"}
      </StatusBadge>
      {facts.length > 0 && <p>{facts.join(", ")}</p>}
      {detection.is_synthetic && (
        <ErrorNote>
          The server simulates which tokens are accepted. It cannot be measured.
        </ErrorNote>
      )}
      {detection.detail && (
        <p className="text-xs text-muted-foreground">{detection.detail}</p>
      )}
    </>
  );
}
