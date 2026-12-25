import { Sparkles } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";

export default function QualityEvaluationPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Quality Evaluation"
        description="Response quality scoring across models and prompts."
      />

      <div className="px-6">
        <EmptyState
          icon={Sparkles}
          title="No evaluations yet"
          description="Quality scores (exact match, ROUGE, or LLM-judge) appear here once a benchmark job runs a prompt set."
        />
      </div>
    </div>
  );
}
