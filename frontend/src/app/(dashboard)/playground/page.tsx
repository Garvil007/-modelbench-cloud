"use client";

import { useEffect, useState } from "react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { GenerateResult, InferenceEngine } from "@/lib/inference-types";
import { EngineOptions, defaultEngineId } from "@/components/data-display/engine-options";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";

const selectClassName =
  "h-8 w-full rounded-lg border border-input bg-transparent px-2.5 py-1 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50 dark:bg-input/30";

export default function PlaygroundPage() {
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [engines, setEngines] = useState<InferenceEngine[]>([]);
  const [modelId, setModelId] = useState("");
  const [engineId, setEngineId] = useState("");
  const [prompt, setPrompt] = useState("");
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(256);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<GenerateResult | null>(null);

  useEffect(() => {
    async function load() {
      const [modelList, engineList] = await Promise.all([
        apiFetch<RegisteredModel[]>("/api/v1/models?limit=200"),
        apiFetch<InferenceEngine[]>("/api/v1/engines"),
      ]);
      setModels(modelList);
      setEngines(engineList);
      if (modelList.length > 0) setModelId(modelList[0].id);
      setEngineId(defaultEngineId(engineList));
    }
    load().catch((caught: unknown) =>
      setError(errorMessage(caught, "Could not load this page"))
    );
  }, []);

  async function handleGenerate() {
    if (!modelId || !engineId || !prompt.trim()) return;

    async function run() {
      setLoading(true);
      setError(null);
      setResult(null);
      try {
        const data = await apiFetch<GenerateResult>("/api/v1/inference/generate", {
          method: "POST",
          body: JSON.stringify({
            model_id: modelId,
            engine_id: engineId,
            prompt,
            temperature,
            max_tokens: maxTokens,
          }),
        });
        setResult(data);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Generation failed");
      } finally {
        setLoading(false);
      }
    }
    void run();
  }

  return (
    <div className="flex flex-col gap-4 p-4 md:p-6">
      <div>
        <h1 className="font-heading text-xl font-semibold tracking-tight">Playground</h1>
        <p className="text-sm text-muted-foreground">
          Run a prompt against a registered model through a configured inference engine.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-[360px_1fr]">
        <Card>
          <CardHeader>
            <CardTitle>Configuration</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="model-select">Model</Label>
              <select
                id="model-select"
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
              <Label htmlFor="engine-select">Inference engine</Label>
              <select
                id="engine-select"
                className={selectClassName}
                value={engineId}
                onChange={(e) => setEngineId(e.target.value)}
              >
                {engines.length === 0 && <option value="">No engines configured</option>}
                <EngineOptions engines={engines} />
              </select>
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="temperature">Temperature: {temperature.toFixed(2)}</Label>
              <input
                id="temperature"
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
              />
            </div>

            <div className="flex flex-col gap-1.5">
              <Label htmlFor="max-tokens">Max output tokens</Label>
              <Input
                id="max-tokens"
                type="number"
                min={1}
                max={4096}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
              />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Prompt</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <textarea
              className="min-h-32 w-full rounded-lg border border-input bg-transparent p-2.5 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 dark:bg-input/30"
              placeholder="Enter a prompt..."
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
            <div>
              <Button
                onClick={handleGenerate}
                disabled={loading || !modelId || !engineId || !prompt.trim()}
              >
                {loading ? "Generating..." : "Generate"}
              </Button>
            </div>

            {error && (
              <p className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive">
                {error}
              </p>
            )}

            {result && (
              <div className="flex flex-col gap-2 rounded-lg border border-border p-3">
                <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                  <Badge variant="secondary">{result.engine_type}</Badge>
                  <span>{result.model_name}</span>
                  <span>·</span>
                  <span>{result.generation_time_ms.toFixed(0)} ms generation</span>
                  {result.tokens_generated !== null && (
                    <>
                      <span>·</span>
                      <span>{result.tokens_generated} tokens</span>
                    </>
                  )}
                </div>
                <p className="whitespace-pre-wrap text-sm">{result.text}</p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
