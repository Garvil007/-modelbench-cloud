"use client";

import { useState } from "react";
import { Server } from "lucide-react";
import { EmptyState } from "@/components/data-display/empty-state";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { StatusBadge } from "@/components/data-display/status-badge";
import { ErrorNote } from "@/components/evaluation/shared";
import { DemoBadge } from "@/components/reports/demo-badge";
import { EngineForm } from "@/components/settings/engine-form";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { errorMessage, useHeldApi } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type { InferenceEngine } from "@/lib/inference-types";

export function EnginePanel({ canEdit }: { canEdit: boolean }) {
  const [version, setVersion] = useState(0);
  const [isAdding, setIsAdding] = useState(false);
  // The fragment is not sent. It only reloads the list after a change.
  const { data: engines, error } = useHeldApi<InferenceEngine[]>(
    `/api/v1/engines#${version}`
  );
  const reload = () => setVersion((current) => current + 1);

  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1.5">
          <CardTitle>Inference engines</CardTitle>
          <CardDescription>
            {canEdit
              ? "What runs the models: Transformers in the worker, or a vLLM, SGLang or llama.cpp server."
              : "An administrator can add and disable engines."}
          </CardDescription>
        </div>
        {canEdit && !isAdding && (
          <Button size="sm" onClick={() => setIsAdding(true)}>
            Add engine
          </Button>
        )}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {isAdding && (
          <EngineForm
            onClose={() => setIsAdding(false)}
            onCreated={() => {
              setIsAdding(false);
              reload();
            }}
          />
        )}
        {error && <ErrorNote>{error}</ErrorNote>}
        {!engines && !error && <TableRowsSkeleton rows={2} />}
        {engines?.length === 0 && !isAdding && (
          <EmptyState
            icon={Server}
            title="No engines yet"
            description="Every benchmark needs one."
          />
        )}
        {engines && engines.length > 0 && (
          <ul className="flex flex-col divide-y">
            {engines.map((engine) => (
              <EngineRow
                key={engine.id}
                engine={engine}
                canEdit={canEdit}
                onDisabled={reload}
              />
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function EngineRow({
  engine,
  canEdit,
  onDisabled,
}: {
  engine: InferenceEngine;
  canEdit: boolean;
  onDisabled: () => void;
}) {
  const [isConfirming, setIsConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function disable() {
    setError(null);
    try {
      await apiFetch(`/api/v1/engines/${engine.id}`, { method: "DELETE" });
      onDisabled();
    } catch (caught) {
      setError(errorMessage(caught, "The engine could not be disabled"));
    }
  }

  return (
    <li className="flex flex-col gap-2 py-3 first:pt-0 last:pb-0">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-col gap-1">
          <span className="flex flex-wrap items-center gap-2 text-sm font-medium">
            {engine.name}
            {engine.is_demo && <DemoBadge />}
          </span>
          <span className="text-xs break-all text-muted-foreground">
            {[engine.engine_type, engine.model_path, `device ${engine.device}`]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge status={engine.unavailable_reason ? "warning" : "success"}>
            {engine.unavailable_reason ?? "Worker connected"}
          </StatusBadge>
          {canEdit &&
            (isConfirming ? (
              <>
                <Button variant="destructive" size="sm" onClick={() => void disable()}>
                  Disable now
                </Button>
                <Button variant="ghost" size="sm" onClick={() => setIsConfirming(false)}>
                  Keep
                </Button>
              </>
            ) : (
              <Button
                variant="outline"
                size="sm"
                aria-label={`Disable ${engine.name}`}
                onClick={() => setIsConfirming(true)}
              >
                Disable
              </Button>
            ))}
        </div>
      </div>
      {isConfirming && (
        <p className="text-xs text-muted-foreground">
          New runs can no longer use it. Finished runs and reports stay. It cannot be
          enabled again here.
        </p>
      )}
      {error && <ErrorNote>{error}</ErrorNote>}
    </li>
  );
}
