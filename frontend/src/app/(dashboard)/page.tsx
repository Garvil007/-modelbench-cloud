import Link from "next/link";
import { Boxes, FlaskConical, LineChart, Plus } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { ChartCard } from "@/components/data-display/chart-card";
import { Button } from "@/components/ui/button";

export default function OverviewPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Welcome back"
        description="Here's what's happening with your benchmarks."
        action={
          <Button render={<Link href="/benchmarks" />} nativeButton={false}>
            <Plus className="h-4 w-4" />
            New benchmark
          </Button>
        }
      />

      <div className="flex flex-col gap-4 px-6">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <ChartCard
            title="Recent benchmark activity"
            description="Jobs you've run in the last 7 days"
            className="lg:col-span-2"
          >
            <EmptyState
              icon={FlaskConical}
              title="No benchmarks run yet"
              description="Start your first benchmark to see activity, latency, and throughput here."
            />
          </ChartCard>

          <ChartCard title="Model comparison" description="Across registered models">
            <EmptyState
              icon={Boxes}
              title="No models to compare"
              description="Register at least two models to compare them."
            />
          </ChartCard>
        </div>

        <ChartCard
          title="Performance trend"
          description="Latency and throughput over time"
        >
          <EmptyState
            icon={LineChart}
            title="No performance data yet"
            description="Trends appear here once a benchmark job completes with real measurements."
          />
        </ChartCard>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <ChartCard title="Recent jobs">
            <EmptyState
              icon={FlaskConical}
              title="No jobs yet"
              description="Jobs you queue will show their live status here."
            />
          </ChartCard>

          <ChartCard title="Registered models" action={
            <Button variant="ghost" size="sm" render={<Link href="/models" />} nativeButton={false}>
              View all
            </Button>
          }>
            <EmptyState
              icon={Boxes}
              title="No models registered"
              description="Add a model from the Model Registry to start benchmarking."
            />
          </ChartCard>
        </div>
      </div>
    </div>
  );
}
