"use client";

import { useState } from "react";
import { apiFetch } from "@/lib/api-client";
import {
  checkDatasetLength,
  DatasetFileError,
  readDatasetFile,
} from "@/lib/dataset-file";
import type { EvaluationDataset, EvaluationExample, Page } from "@/lib/evaluation-types";
import { errorMessage, useApi } from "@/hooks/use-api";
import {
  ErrorNote,
  Field,
  Pager,
  Select,
  TextBlock,
} from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";

const PREVIEW_SIZE = 3;
const SAMPLE_PATH = "/evaluation-sample.jsonl";
const PLACEHOLDER = `{"prompt": "Capital of France?", "expected_output": "Paris"}
{"prompt": "Why is the sky blue?", "reference_answer": "Air scatters blue light most."}`;

function DatasetForm({ onCreated }: { onCreated: (dataset: EvaluationDataset) => void }) {
  const [name, setName] = useState("");
  const [jsonl, setJsonl] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function load(source: Promise<string>, suggestedName: string) {
    setError(null);
    try {
      setJsonl(await source);
      setName((current) => current || suggestedName);
    } catch (err) {
      // What was loaded before must not be saved under the new file's name.
      setJsonl("");
      setError(
        err instanceof DatasetFileError ? err.message : "That file could not be read."
      );
    }
  }

  async function fetchSample(): Promise<string> {
    const response = await fetch(SAMPLE_PATH);
    if (!response.ok) throw new Error(`Sample request failed: ${response.status}`);
    return response.text();
  }

  async function save() {
    setSaving(true);
    setError(null);
    try {
      checkDatasetLength(jsonl);
      const dataset = await apiFetch<EvaluationDataset>("/api/v1/evaluation-datasets", {
        method: "POST",
        body: JSON.stringify({ name, jsonl }),
      });
      setName("");
      setJsonl("");
      onCreated(dataset);
    } catch (err) {
      setError(
        err instanceof DatasetFileError
          ? err.message
          : errorMessage(err, "Failed to save the dataset")
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <Field label="Dataset name" htmlFor="dataset-name">
          <Input
            id="dataset-name"
            value={name}
            maxLength={255}
            onChange={(e) => setName(e.target.value)}
          />
        </Field>
        <Field label="Upload a JSONL file" htmlFor="dataset-file">
          <Input
            id="dataset-file"
            type="file"
            accept=".jsonl,.ndjson,.txt"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void load(readDatasetFile(file), file.name.replace(/\.\w+$/, ""));
            }}
          />
        </Field>
      </div>
      <Field
        label="Examples, one JSON object per line"
        htmlFor="dataset-jsonl"
        hint='Fields: prompt (required), expected_output, reference_answer, metadata. To check structure, set metadata to {"response_format": "json"} and optionally add a "json_schema".'
      >
        <textarea
          id="dataset-jsonl"
          rows={6}
          spellCheck={false}
          placeholder={PLACEHOLDER}
          value={jsonl}
          onChange={(e) => setJsonl(e.target.value)}
          className="w-full rounded-md border bg-background p-3 font-mono text-xs"
        />
      </Field>
      {error && <ErrorNote>{error}</ErrorNote>}
      <div className="flex gap-2">
        <Button onClick={save} disabled={saving || !name.trim() || !jsonl.trim()}>
          {saving ? "Saving…" : "Save dataset"}
        </Button>
        <Button variant="outline" onClick={() => void load(fetchSample(), "sample")}>
          Load sample
        </Button>
      </div>
    </div>
  );
}

function DatasetInfo({ dataset }: { dataset: EvaluationDataset }) {
  const [page, setPage] = useState(0);
  const { data, error } = useApi<Page<EvaluationExample>>(
    `/api/v1/evaluation-datasets/${dataset.id}/examples?skip=${page * PREVIEW_SIZE}&limit=${PREVIEW_SIZE}`
  );
  const facts = [
    ["Examples", dataset.example_count],
    ["With expected output (exact match)", dataset.expected_output_count],
    ["With reference answer (similarity)", dataset.reference_answer_count],
    ["With structure check", dataset.structured_count],
  ] as const;

  return (
    <div className="flex flex-col gap-4">
      <dl className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {facts.map(([label, value]) => (
          <div key={label}>
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="text-lg font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs break-all text-muted-foreground">
        SHA-256 {dataset.content_sha256}. Datasets can&apos;t be edited, so every run on
        this one sees the same content.
      </p>
      {error && <ErrorNote>{error}</ErrorNote>}
      {data?.items.map((example) => (
        <div
          key={example.id}
          className="grid grid-cols-1 gap-3 border-t pt-3 md:grid-cols-2"
        >
          <TextBlock label={`Prompt ${example.position + 1}`} text={example.prompt} />
          <div className="flex min-w-0 flex-col gap-3">
            {example.expected_output != null && (
              <TextBlock label="Expected output" text={example.expected_output} />
            )}
            {example.reference_answer != null && (
              <TextBlock label="Reference answer" text={example.reference_answer} />
            )}
            {example.metadata && (
              <TextBlock label="Metadata" text={JSON.stringify(example.metadata)} />
            )}
          </div>
        </div>
      ))}
      <Pager
        page={page}
        pageSize={PREVIEW_SIZE}
        total={dataset.example_count}
        onChange={setPage}
      />
    </div>
  );
}

interface DatasetPanelProps {
  datasets: EvaluationDataset[];
  selectedId: string;
  onSelect: (id: string) => void;
  onCreated: (dataset: EvaluationDataset) => void;
}

export function DatasetPanel({
  datasets,
  selectedId,
  onSelect,
  onCreated,
}: DatasetPanelProps) {
  const [adding, setAdding] = useState(false);
  const selected = datasets.find((d) => d.id === selectedId);
  const showForm = adding || datasets.length === 0;

  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between">
        <CardTitle>Dataset</CardTitle>
        {datasets.length > 0 && (
          <Button variant="outline" size="sm" onClick={() => setAdding(!adding)}>
            {adding ? "Cancel" : "Add dataset"}
          </Button>
        )}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {showForm ? (
          <DatasetForm
            onCreated={(dataset) => {
              setAdding(false);
              onCreated(dataset);
            }}
          />
        ) : (
          <>
            <Field label="Evaluation dataset" htmlFor="dataset-select">
              <Select
                id="dataset-select"
                value={selectedId}
                onChange={(e) => onSelect(e.target.value)}
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </Select>
            </Field>
            {selected && <DatasetInfo key={selected.id} dataset={selected} />}
          </>
        )}
      </CardContent>
    </Card>
  );
}
