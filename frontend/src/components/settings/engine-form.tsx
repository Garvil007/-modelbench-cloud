"use client";

import { useState } from "react";
import { ErrorNote, Field, Select } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type { EngineCreate, EngineType, InferenceEngine } from "@/lib/inference-types";

const EMPTY = { name: "", model: "", endpoint: "", apiKey: "" };

export function EngineForm({
  onCreated,
  onClose,
}: {
  onCreated: () => void;
  onClose: () => void;
}) {
  const [type, setType] = useState<EngineType>("transformers");
  const [text, setText] = useState(EMPTY);
  const [device, setDevice] = useState("cpu");
  const [isDemo, setIsDemo] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isLocal = type === "transformers";

  function bind(key: keyof typeof EMPTY) {
    return {
      value: text[key],
      onChange: (event: React.ChangeEvent<HTMLInputElement>) =>
        setText((current) => ({ ...current, [key]: event.target.value })),
    };
  }

  async function save(event: React.FormEvent) {
    event.preventDefault();
    setIsSaving(true);
    setError(null);
    const payload: EngineCreate = {
      name: text.name.trim(),
      engine_type: type,
      model_path: text.model.trim() || null,
      endpoint_url: isLocal ? null : text.endpoint.trim(),
      api_key: isLocal ? null : text.apiKey.trim() || null,
      device: isLocal ? device : "auto",
      is_demo: !isLocal && isDemo,
    };
    try {
      await apiFetch<InferenceEngine>("/api/v1/engines", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      onCreated();
    } catch (caught) {
      setError(errorMessage(caught, "The engine could not be saved"));
      setIsSaving(false);
    }
  }

  return (
    <form
      aria-label="Add engine"
      onSubmit={(event) => void save(event)}
      className="grid gap-4 rounded-lg border p-4 sm:grid-cols-2"
    >
      <Field label="Name" htmlFor="engine-name">
        <Input
          id="engine-name"
          required
          maxLength={100}
          placeholder="qwen-0.5b-gpu"
          {...bind("name")}
        />
      </Field>
      <Field label="Type" htmlFor="engine-type">
        <Select
          id="engine-type"
          value={type}
          onChange={(event) => setType(event.target.value as EngineType)}
        >
          <option value="transformers">Transformers, in the worker</option>
          <option value="vllm">vLLM server</option>
          <option value="sglang">SGLang server</option>
          <option value="llamacpp">llama.cpp server (GGUF)</option>
        </Select>
      </Field>
      <Field
        label={isLocal ? "Hugging Face model" : "Served model name (optional)"}
        htmlFor="engine-model"
        hint={isLocal ? "It must be in the worker's ALLOWED_MODEL_IDS." : undefined}
      >
        <Input
          id="engine-model"
          required={isLocal}
          maxLength={500}
          placeholder="Qwen/Qwen2.5-0.5B-Instruct"
          {...bind("model")}
        />
      </Field>
      {isLocal ? (
        <Field
          label="Device"
          htmlFor="engine-device"
          hint="CUDA needs a connected GPU worker."
        >
          <Select
            id="engine-device"
            value={device}
            onChange={(event) => setDevice(event.target.value)}
          >
            <option value="cpu">CPU</option>
            <option value="cuda">NVIDIA GPU (CUDA)</option>
          </Select>
        </Field>
      ) : (
        <>
          <Field
            label="Server address"
            htmlFor="engine-endpoint"
            hint="For vLLM it ends in /v1. Its host must be in the worker's ALLOWED_ENGINE_HOSTS."
          >
            <Input
              id="engine-endpoint"
              type="url"
              required
              maxLength={500}
              placeholder="http://vllm:8000/v1"
              {...bind("endpoint")}
            />
          </Field>
          <Field
            label="API key reference (optional)"
            htmlFor="engine-key"
            hint="The name of a variable on the worker, never the key itself."
          >
            <Input
              id="engine-key"
              maxLength={200}
              autoComplete="off"
              pattern="env:ENGINE_API_KEY[A-Z0-9_]*"
              title="env: followed by a variable name that starts with ENGINE_API_KEY"
              placeholder="env:ENGINE_API_KEY_VLLM"
              {...bind("apiKey")}
            />
          </Field>
          <label className="flex items-start gap-2 text-sm sm:col-span-2">
            <input
              type="checkbox"
              className="mt-0.5 accent-primary"
              checked={isDemo}
              onChange={(event) => setIsDemo(event.target.checked)}
            />
            This server runs no real model. Mark its results as demo data.
          </label>
        </>
      )}
      {error && (
        <div className="sm:col-span-2">
          <ErrorNote>{error}</ErrorNote>
        </div>
      )}
      <div className="flex gap-2 sm:col-span-2">
        <Button type="submit" size="sm" disabled={isSaving}>
          {isSaving ? "Saving…" : "Save engine"}
        </Button>
        <Button type="button" variant="ghost" size="sm" onClick={onClose}>
          Close
        </Button>
      </div>
    </form>
  );
}
