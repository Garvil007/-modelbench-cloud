"use client";

import { useState } from "react";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { SetupNeeded } from "@/components/data-display/setup-needed";
import { ErrorNote, Field } from "@/components/evaluation/shared";
import { NumberField } from "@/components/forms/number-field";
import { defaultTarget, RunTarget } from "@/components/forms/run-target";
import { PageHeader } from "@/components/layout/page-header";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { errorMessage } from "@/hooks/use-api";
import { useWorkspace, type Workspace } from "@/hooks/use-workspace";
import { apiFetch } from "@/lib/api-client";
import type { GenerateResult } from "@/lib/inference-types";

const DEFAULT_MAX_TOKENS = 256;

export default function PlaygroundPage() {
  const { workspace, error } = useWorkspace();
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Playground"
        description="Try one prompt on a registered model and engine."
      />
      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {error && <ErrorNote>{error}</ErrorNote>}
        {!workspace && !error && <TableRowsSkeleton />}
        {workspace &&
          (workspace.models.length === 0 || workspace.engines.length === 0 ? (
            <SetupNeeded workspace={workspace} />
          ) : (
            <Playground workspace={workspace} />
          ))}
      </div>
    </div>
  );
}

function Playground({ workspace }: { workspace: Workspace }) {
  const [target, setTarget] = useState(() => defaultTarget(workspace));
  const [prompt, setPrompt] = useState("");
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState<number | null>(DEFAULT_MAX_TOKENS);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [answer, setAnswer] = useState<{
    result: GenerateResult;
    isDemo: boolean;
  } | null>(null);

  async function generate(event: React.FormEvent) {
    event.preventDefault();
    setIsRunning(true);
    setError(null);
    setAnswer(null);
    try {
      const result = await apiFetch<GenerateResult>("/api/v1/inference/generate", {
        method: "POST",
        body: JSON.stringify({
          model_id: target.modelId,
          engine_id: target.engineId,
          prompt,
          temperature,
          max_tokens: maxTokens,
        }),
      });
      const engine = workspace.engines.find((item) => item.id === target.engineId);
      setAnswer({ result, isDemo: engine?.is_demo ?? false });
    } catch (caught) {
      setError(errorMessage(caught, "The text could not be generated"));
    } finally {
      setIsRunning(false);
    }
  }

  return (
    <form
      onSubmit={(event) => void generate(event)}
      className="grid items-start gap-4 lg:grid-cols-[320px_minmax(0,1fr)]"
    >
      <Card>
        <CardHeader>
          <CardTitle>Configuration</CardTitle>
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
            label={`Temperature: ${temperature.toFixed(2)}`}
            htmlFor="playground-temperature"
          >
            <input
              id="playground-temperature"
              type="range"
              min={0}
              max={2}
              step={0.05}
              value={temperature}
              className="accent-primary"
              onChange={(event) => setTemperature(Number(event.target.value))}
            />
          </Field>
          <NumberField
            label="Max output tokens"
            initial={DEFAULT_MAX_TOKENS}
            min={1}
            max={4096}
            onChange={setMaxTokens}
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Prompt</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <textarea
            aria-label="Prompt"
            className="min-h-32 w-full rounded-lg border border-input bg-transparent p-2.5 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 dark:bg-input/30"
            placeholder="Explain what a token is, in one sentence."
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
          />
          <div>
            <Button
              type="submit"
              disabled={isRunning || maxTokens === null || !prompt.trim()}
            >
              {isRunning ? "Generating…" : "Generate"}
            </Button>
          </div>
          {isRunning && (
            <p role="status" className="text-xs text-muted-foreground">
              The worker loads a local model for every request, so this can take a while.
            </p>
          )}
          {error && <ErrorNote>{error}</ErrorNote>}
          {answer && <Answer {...answer} />}
        </CardContent>
      </Card>
    </form>
  );
}

function Answer({ result, isDemo }: { result: GenerateResult; isDemo: boolean }) {
  const facts = [
    result.model_name,
    `${result.generation_time_ms.toFixed(0)} ms to generate`,
    result.tokens_generated !== null && `${result.tokens_generated} tokens`,
  ].filter(Boolean);
  return (
    <div className="flex flex-col gap-2 rounded-lg border p-3">
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Badge variant="secondary">{result.engine_type}</Badge>
        {isDemo && <DemoBadge />}
        <span>{facts.join(" · ")}</span>
      </div>
      <p className="text-sm break-words whitespace-pre-wrap">
        {result.text || "The model returned no text."}
      </p>
    </div>
  );
}
