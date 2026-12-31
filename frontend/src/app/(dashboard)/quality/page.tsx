"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES } from "@/lib/benchmark-types";
import {
  runLabel,
  type EvaluationDataset,
  type EvaluationRun,
} from "@/lib/evaluation-types";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import { errorMessage } from "@/hooks/use-api";
import { useRunId } from "@/hooks/use-run-id";
import { DatasetPanel } from "@/components/evaluation/dataset-panel";
import { MethodologyNote } from "@/components/evaluation/methodology-note";
import { RunForm } from "@/components/evaluation/run-form";
import { RunPanel, RunStatus } from "@/components/evaluation/run-panel";
import { ErrorNote } from "@/components/evaluation/shared";
import { EmptyState } from "@/components/data-display/empty-state";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { DemoBadge } from "@/components/reports/demo-badge";
import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const POLL_INTERVAL_MS = 1500;

interface Catalog {
  models: RegisteredModel[];
  engines: InferenceEngine[];
  demoEngineIds: ReadonlySet<string>;
}

export default function QualityEvaluationPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [datasets, setDatasets] = useState<EvaluationDataset[]>([]);
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [datasetId, setDatasetId] = useState("");
  const [runId, setRunId] = useRunId();
  const [error, setError] = useState<string | null>(null);

  // Only the first load opens the run in the address.
  const initialRunId = useRef(runId);

  useEffect(() => {
    async function load() {
      try {
        const [models, engines, datasetList, runList] = await Promise.all([
          apiFetch<RegisteredModel[]>("/api/v1/models?limit=200"),
          apiFetch<InferenceEngine[]>("/api/v1/engines?include_disabled=true"),
          apiFetch<EvaluationDataset[]>("/api/v1/evaluation-datasets"),
          apiFetch<EvaluationRun[]>("/api/v1/evaluations?limit=200"),
        ]);
        setCatalog({
          models,
          engines: engines.filter((engine) => engine.is_active),
          demoEngineIds: new Set(
            engines.filter((engine) => engine.is_demo).map((engine) => engine.id)
          ),
        });
        setDatasets(datasetList);
        setRuns(runList);
        const opened = runList.find((run) => run.id === initialRunId.current);
        setDatasetId(opened?.dataset_id ?? datasetList[0]?.id ?? "");
      } catch (err) {
        setError(errorMessage(err, "Can't reach the API"));
      }
    }
    void load();
  }, []);

  const showStarted = useCallback(
    (run: EvaluationRun) => {
      setRuns((current) => [run, ...current]);
      setRunId(run.id);
    },
    [setRunId]
  );

  const replaceRun = useCallback((updated: EvaluationRun) => {
    setRuns((current) => current.map((run) => (run.id === updated.id ? updated : run)));
  }, []);

  const selectedRun = runs.find((run) => run.id === runId);
  // Every unfinished run, not just the selected one: a finished run becomes a
  // baseline option. Joined into a string so the effect only restarts on change.
  const activeRunIds = runs
    .filter((run) => !TERMINAL_STATUSES.includes(run.status))
    .map((run) => run.id)
    .join(",");

  useEffect(() => {
    if (!activeRunIds) return;
    let isStopped = false;
    let timer: ReturnType<typeof setTimeout>;

    async function poll() {
      try {
        const updated = await Promise.all(
          activeRunIds
            .split(",")
            .map((id) => apiFetch<EvaluationRun>(`/api/v1/evaluations/${id}`))
        );
        if (isStopped) return;
        setError(null);
        updated.forEach(replaceRun);
      } catch (err) {
        if (isStopped) return;
        setError(errorMessage(err, "Lost contact with the API. Retrying."));
      }
      timer = setTimeout(poll, POLL_INTERVAL_MS);
    }

    void poll();
    return () => {
      isStopped = true;
      clearTimeout(timer);
    };
  }, [activeRunIds, replaceRun]);

  const dataset = datasets.find((d) => d.id === datasetId);
  const datasetRuns = runs.filter((run) => run.dataset_id === datasetId);
  const completedRuns = datasetRuns.filter((run) => run.status === "completed");

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Quality Evaluation"
        description="Compare a model's responses across inference engines and quantizations on a fixed dataset."
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {error && <ErrorNote>{error}</ErrorNote>}
        {!catalog && !error && <TableRowsSkeleton rows={3} />}
        {catalog && (
          <>
            <MethodologyNote />
            <DatasetPanel
              datasets={datasets}
              selectedId={datasetId}
              onSelect={(id) => {
                setDatasetId(id);
                setRunId(null);
              }}
              onCreated={(created) => {
                setDatasets((current) => [created, ...current]);
                setDatasetId(created.id);
                setRunId(null);
              }}
            />
            {catalog.models.length === 0 || catalog.engines.length === 0 ? (
              <EmptyState
                icon={Sparkles}
                title="Nothing to evaluate yet"
                description="Register a model and set up an inference engine to run an evaluation."
              />
            ) : (
              dataset && (
                <RunForm
                  models={catalog.models}
                  engines={catalog.engines}
                  dataset={dataset}
                  baselines={completedRuns}
                  onStarted={showStarted}
                />
              )
            )}
            {datasetRuns.length > 0 && (
              <Card>
                <CardHeader>
                  <CardTitle>Runs on this dataset</CardTitle>
                </CardHeader>
                <CardContent className="flex flex-col gap-1">
                  {datasetRuns.map((run) => (
                    <button
                      key={run.id}
                      type="button"
                      aria-pressed={run.id === runId}
                      onClick={() => setRunId(run.id)}
                      className="flex flex-wrap items-center gap-2 rounded-md p-1.5 text-left text-sm hover:bg-muted aria-pressed:bg-muted"
                    >
                      <span>{runLabel(run)}</span>
                      <RunStatus status={run.status} />
                      {catalog?.demoEngineIds.has(run.inference_engine_id) && (
                        <DemoBadge />
                      )}
                      <span className="text-xs text-muted-foreground">
                        {new Date(run.created_at).toLocaleString()}
                      </span>
                    </button>
                  ))}
                </CardContent>
              </Card>
            )}
            {selectedRun && (
              <RunPanel
                key={selectedRun.id}
                run={selectedRun}
                baselines={completedRuns.filter((run) => run.id !== selectedRun.id)}
                onChanged={replaceRun}
                onStarted={showStarted}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}
