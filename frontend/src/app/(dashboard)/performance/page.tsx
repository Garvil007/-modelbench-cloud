import { LineChart } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { ChartCard } from "@/components/data-display/chart-card";
import { EmptyState } from "@/components/data-display/empty-state";

export default function PerformancePage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Performance"
        description="Latency, throughput, and memory trends across your benchmark runs."
      />

      <div className="grid grid-cols-1 gap-4 px-6 lg:grid-cols-2">
        <ChartCard title="Latency (p50 / p99)" description="Milliseconds per request">
          <EmptyState
            icon={LineChart}
            title="No latency data yet"
            description="Run a benchmark job to see latency percentiles here."
          />
        </ChartCard>

        <ChartCard title="Throughput" description="Tokens per second">
          <EmptyState
            icon={LineChart}
            title="No throughput data yet"
            description="Throughput appears once a job records real measurements."
          />
        </ChartCard>

        <ChartCard title="Memory usage" description="Peak VRAM / RAM per job">
          <EmptyState
            icon={LineChart}
            title="No memory data yet"
            description="Memory usage is captured during job execution."
          />
        </ChartCard>

        <ChartCard title="Trend over time" description="Across all completed jobs">
          <EmptyState
            icon={LineChart}
            title="Not enough history yet"
            description="Trends need at least two completed benchmark jobs."
          />
        </ChartCard>
      </div>
    </div>
  );
}
