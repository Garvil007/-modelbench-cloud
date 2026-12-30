"use client";

import { useEffect, useMemo, useState } from "react";
import { Boxes, ChevronLeft, ChevronRight, Loader2, Search } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { CardSkeleton } from "@/components/data-display/loading-state";
import {
  RegisteredModelCard,
  DiscoveredModelCard,
} from "@/components/data-display/model-card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ErrorNote } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { HFSearchResult, RegisteredModel } from "@/lib/huggingface-types";

const PAGE_SIZE = 12;

const TASK_OPTIONS = [
  { value: "", label: "Any task" },
  { value: "text-generation", label: "Text generation" },
  { value: "text-classification", label: "Text classification" },
  { value: "text2text-generation", label: "Text-to-text" },
  { value: "question-answering", label: "Question answering" },
  { value: "feature-extraction", label: "Embeddings" },
  { value: "summarization", label: "Summarization" },
  { value: "translation", label: "Translation" },
];

function selectClass() {
  return "h-8 rounded-lg border border-input bg-transparent px-2.5 text-sm outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 dark:bg-input/30";
}

export default function ModelsPage() {
  const [tab, setTab] = useState<"workspace" | "discover">("workspace");

  // Workspace (registered) state
  const [workspaceModels, setWorkspaceModels] = useState<RegisteredModel[]>([]);
  const [workspaceLoading, setWorkspaceLoading] = useState(true);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [workspaceSearch, setWorkspaceSearch] = useState("");

  // Discover (Hugging Face) state
  const [query, setQuery] = useState("");
  const [task, setTask] = useState("");
  const [architecture, setArchitecture] = useState("");
  const [minParams, setMinParams] = useState("");
  const [maxParams, setMaxParams] = useState("");
  const [offset, setOffset] = useState(0);
  const [result, setResult] = useState<HFSearchResult | null>(null);
  const [discoverLoading, setDiscoverLoading] = useState(false);
  const [discoverError, setDiscoverError] = useState<string | null>(null);
  const [registeringId, setRegisteringId] = useState<string | null>(null);

  const registeredHfIds = useMemo(
    () => new Set(workspaceModels.map((m) => m.hf_model_id).filter(Boolean)),
    [workspaceModels]
  );

  async function loadWorkspace() {
    setWorkspaceLoading(true);
    try {
      const models = await apiFetch<RegisteredModel[]>("/api/v1/models?limit=200");
      setWorkspaceModels(models);
      setWorkspaceError(null);
    } catch (caught) {
      setWorkspaceError(errorMessage(caught, "Models could not be loaded"));
    } finally {
      setWorkspaceLoading(false);
    }
  }

  useEffect(() => {
    async function run() {
      await loadWorkspace();
    }
    void run();
  }, []);

  useEffect(() => {
    if (tab !== "discover") return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setDiscoverLoading(true);
      setDiscoverError(null);
      try {
        const params = new URLSearchParams();
        if (query) params.set("q", query);
        if (task) params.set("task", task);
        if (architecture) params.set("architecture", architecture);
        if (minParams) params.set("min_params", minParams);
        if (maxParams) params.set("max_params", maxParams);
        params.set("limit", String(PAGE_SIZE));
        params.set("offset", String(offset));

        const data = await apiFetch<HFSearchResult>(
          `/api/v1/huggingface/models?${params.toString()}`,
          {
            signal: controller.signal,
          }
        );
        setResult(data);
      } catch (err) {
        if (err instanceof ApiError) setDiscoverError(err.message);
        else if (!(err instanceof DOMException))
          setDiscoverError("Search failed. Try again.");
      } finally {
        // A newer search is loading when this one was cancelled.
        if (!controller.signal.aborted) setDiscoverLoading(false);
      }
    }, 350);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [tab, query, task, architecture, minParams, maxParams, offset]);

  function resetAndSearch() {
    setOffset(0);
  }

  async function handleRegister(hfModelId: string) {
    setRegisteringId(hfModelId);
    setDiscoverError(null);
    try {
      await apiFetch("/api/v1/models/from-huggingface", {
        method: "POST",
        body: JSON.stringify({ hf_model_id: hfModelId }),
      });
      await loadWorkspace();
    } catch (caught) {
      setDiscoverError(errorMessage(caught, "The model could not be registered"));
    } finally {
      setRegisteringId(null);
    }
  }

  const filteredWorkspace = workspaceModels.filter((m) =>
    m.name.toLowerCase().includes(workspaceSearch.toLowerCase())
  );

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Model Registry"
        description="Models available to benchmark, and the Hugging Face catalog to discover new ones."
      />

      <div className="flex flex-col gap-4 px-4 pb-6 sm:px-6">
        <Tabs value={tab} onValueChange={(v) => setTab(v as "workspace" | "discover")}>
          <TabsList>
            <TabsTrigger value="workspace">Workspace</TabsTrigger>
            <TabsTrigger value="discover">Discover Hugging Face</TabsTrigger>
          </TabsList>

          <TabsContent value="workspace" className="mt-4">
            <div className="flex flex-col gap-4">
              <Input
                value={workspaceSearch}
                onChange={(e) => setWorkspaceSearch(e.target.value)}
                placeholder="Search registered models…"
                aria-label="Search registered models"
                type="search"
                className="max-w-sm"
              />

              {workspaceLoading ? (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {Array.from({ length: 6 }).map((_, i) => (
                    <CardSkeleton key={i} />
                  ))}
                </div>
              ) : workspaceError ? (
                <ErrorNote>{workspaceError}</ErrorNote>
              ) : filteredWorkspace.length === 0 ? (
                <EmptyState
                  icon={Boxes}
                  title={
                    workspaceModels.length ? "No matching models" : "No models registered"
                  }
                  description={
                    workspaceModels.length
                      ? "No registered model has this name."
                      : "Find a model on Hugging Face and register it to benchmark it."
                  }
                  action={
                    <Button size="sm" onClick={() => setTab("discover")}>
                      Discover models
                    </Button>
                  }
                />
              ) : (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {filteredWorkspace.map((model) => (
                    <RegisteredModelCard key={model.id} model={model} />
                  ))}
                </div>
              )}
            </div>
          </TabsContent>

          <TabsContent value="discover" className="mt-4">
            <div className="flex flex-col gap-4">
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex h-8 min-w-[200px] flex-1 items-center gap-2 rounded-lg border border-input bg-transparent px-2.5 dark:bg-input/30">
                  <Search className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                  <input
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      resetAndSearch();
                    }}
                    placeholder="Search Hugging Face models…"
                    aria-label="Search Hugging Face models"
                    className="w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground"
                  />
                </div>

                <select
                  aria-label="Task"
                  value={task}
                  onChange={(e) => {
                    setTask(e.target.value);
                    resetAndSearch();
                  }}
                  className={selectClass()}
                >
                  {TASK_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>

                <Input
                  value={architecture}
                  onChange={(e) => {
                    setArchitecture(e.target.value);
                    resetAndSearch();
                  }}
                  placeholder="Architecture (e.g. Llama)"
                  aria-label="Architecture"
                  className="w-44"
                />

                <Input
                  value={minParams}
                  onChange={(e) => {
                    setMinParams(e.target.value);
                    resetAndSearch();
                  }}
                  placeholder="Min params (B)"
                  aria-label="Minimum parameters, in billions"
                  inputMode="decimal"
                  className="w-32"
                />
                <Input
                  value={maxParams}
                  onChange={(e) => {
                    setMaxParams(e.target.value);
                    resetAndSearch();
                  }}
                  placeholder="Max params (B)"
                  aria-label="Maximum parameters, in billions"
                  inputMode="decimal"
                  className="w-32"
                />
              </div>

              {discoverError ? <ErrorNote>{discoverError}</ErrorNote> : null}

              {discoverLoading ? (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {Array.from({ length: 6 }).map((_, i) => (
                    <CardSkeleton key={i} />
                  ))}
                </div>
              ) : discoverError && !result ? null : !result ||
                result.items.length === 0 ? (
                <EmptyState
                  icon={Search}
                  title="No matching models"
                  description="Try a different search term, or widen your task, architecture, or parameter filters."
                />
              ) : (
                <>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    {result.items.map((model) => (
                      <DiscoveredModelCard
                        key={model.hf_model_id}
                        model={model}
                        isRegistered={registeredHfIds.has(model.hf_model_id)}
                        isRegistering={registeringId === model.hf_model_id}
                        onRegister={() => void handleRegister(model.hf_model_id)}
                      />
                    ))}
                  </div>

                  <div className="flex items-center justify-between text-sm text-muted-foreground">
                    <span>
                      {result.total} result{result.total === 1 ? "" : "s"} · showing{" "}
                      {result.offset + 1}–{result.offset + result.items.length}
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        aria-label="Previous page"
                        onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                        disabled={offset === 0}
                        className="flex h-7 w-7 items-center justify-center rounded-md border border-border disabled:opacity-40"
                      >
                        <ChevronLeft className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        aria-label="Next page"
                        onClick={() => setOffset(offset + PAGE_SIZE)}
                        disabled={!result.has_more}
                        className="flex h-7 w-7 items-center justify-center rounded-md border border-border disabled:opacity-40"
                      >
                        {discoverLoading ? (
                          <Loader2 className="h-4 w-4 animate-spin" />
                        ) : (
                          <ChevronRight className="h-4 w-4" />
                        )}
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}
