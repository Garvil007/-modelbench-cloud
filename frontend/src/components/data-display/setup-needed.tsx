import Link from "next/link";
import { Wrench } from "lucide-react";
import { EmptyState } from "@/components/data-display/empty-state";
import { Button } from "@/components/ui/button";
import type { Workspace } from "@/hooks/use-workspace";

/** Shown in place of a run form while there is no model or no engine. */
export function SetupNeeded({ workspace }: { workspace: Workspace }) {
  const needsModel = workspace.models.length === 0;
  return (
    <EmptyState
      icon={Wrench}
      title={needsModel ? "Register a model first" : "Add an inference engine first"}
      description={
        needsModel
          ? "A run measures one registered model on one inference engine."
          : "An engine is what runs the model: Transformers in the worker, or a vLLM, SGLang or llama.cpp server."
      }
      action={
        <Button
          size="sm"
          nativeButton={false}
          render={<Link href={needsModel ? "/models" : "/settings"} />}
        >
          {needsModel ? "Open Model Registry" : "Open Settings"}
        </Button>
      }
    />
  );
}
