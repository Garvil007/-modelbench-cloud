import { LayoutDashboard } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";

export default function OverviewPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Overview"
        description="Foundation deployed. Benchmark data will appear here once jobs run."
      />
      <div className="px-6">
        <EmptyState
          icon={LayoutDashboard}
          title="No benchmark data yet"
          description="This is the Day 1 foundation build. Model registry, benchmark jobs, and analytics modules are implemented in later milestones."
        />
      </div>
    </div>
  );
}
