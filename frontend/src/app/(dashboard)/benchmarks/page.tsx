import { FlaskConical, Plus } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { Button } from "@/components/ui/button";

export default function BenchmarksPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Benchmark Lab"
        description="Configure and run benchmark jobs."
        action={
          <Button>
            <Plus className="h-4 w-4" />
            New benchmark
          </Button>
        }
      />

      <div className="px-6">
        <EmptyState
          icon={FlaskConical}
          title="No benchmark jobs yet"
          description="Pick a model, an inference engine, and a hardware profile to run your first benchmark."
        />
      </div>
    </div>
  );
}
