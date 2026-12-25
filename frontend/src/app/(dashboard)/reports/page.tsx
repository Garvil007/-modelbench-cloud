import { FileText } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { Button } from "@/components/ui/button";

export default function ReportsPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Reports"
        description="Generated benchmark reports, ready to share."
        action={<Button disabled>Generate report</Button>}
      />

      <div className="px-6">
        <EmptyState
          icon={FileText}
          title="No reports yet"
          description="Reports can be generated once you have at least one completed benchmark job."
        />
      </div>
    </div>
  );
}
