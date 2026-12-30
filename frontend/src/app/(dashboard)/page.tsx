"use client";

import Link from "next/link";
import { Boxes, FlaskConical, Plus, Server, Timer } from "lucide-react";
import { BenchmarkHistory } from "@/components/benchmark/benchmark-history";
import { ChartCard } from "@/components/data-display/chart-card";
import { CardSkeleton, TableRowsSkeleton } from "@/components/data-display/loading-state";
import { MetricCard } from "@/components/data-display/metric-card";
import { ErrorNote } from "@/components/evaluation/shared";
import { PageHeader } from "@/components/layout/page-header";
import { RecentThroughput } from "@/components/overview/recent-throughput";
import { SetupChecklist } from "@/components/overview/setup-checklist";
import { Button } from "@/components/ui/button";
import { useApi } from "@/hooks/use-api";
import { useWorkspace } from "@/hooks/use-workspace";
import { formatMetric } from "@/lib/analytics";
import type { AnalyticsRunList } from "@/lib/analytics-types";
import type { BenchmarkJob } from "@/lib/benchmark-types";
import type { ReportList } from "@/lib/report-types";

const PERIOD_DAYS = 30;

export default function OverviewPage() {
  const { workspace, error: workspaceError } = useWorkspace();
  const { data: jobs, error: jobsError } = useApi<BenchmarkJob[]>(
    "/api/v1/benchmarks?limit=6"
  );
  const { data: analytics, error: analyticsError } = useApi<AnalyticsRunList>(
    `/api/v1/analytics/runs?days=${PERIOD_DAYS}`
  );
  const { data: reports, error: reportsError } = useApi<ReportList>(
    "/api/v1/reports?limit=1"
  );
  const error = workspaceError ?? jobsError ?? analyticsError ?? reportsError;
  const latest = analytics?.runs.at(-1);
  const readyEngines = workspace?.engines.filter((engine) => !engine.unavailable_reason);

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Overview"
        description="Your models, engines and latest measurements."
        action={
          <Button render={<Link href="/benchmarks" />} nativeButton={false}>
            <Plus className="h-4 w-4" />
            New benchmark
          </Button>
        }
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {error && <ErrorNote>{error}</ErrorNote>}

        {workspace && analytics && reports && (
          <SetupChecklist
            hasModel={workspace.models.length > 0}
            hasEngine={workspace.engines.length > 0}
            hasRun={analytics.total > 0 || reports.total > 0}
            hasReport={reports.total > 0}
          />
        )}

        {workspace && readyEngines && analytics ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Registered models"
              value={String(workspace.models.length)}
              icon={Boxes}
            />
            <MetricCard
              label="Engines with a worker"
              value={`${readyEngines.length} of ${workspace.engines.length}`}
              icon={Server}
            />
            <MetricCard
              label={`Completed runs, last ${PERIOD_DAYS} days`}
              value={String(analytics.total)}
              icon={FlaskConical}
            />
            <MetricCard
              label="P95 latency, latest run"
              value={formatMetric("latency_p95_ms", latest?.latency_p95_ms)}
              icon={Timer}
              isDemo={latest?.is_demo}
            />
          </div>
        ) : (
          !error && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {Array.from({ length: 4 }, (_, index) => (
                <CardSkeleton key={index} />
              ))}
            </div>
          )
        )}

        <ChartCard
          title="Throughput of the latest runs"
          description="Output tokens per second. Compare only runs with the same workload; Performance does that for you."
          action={
            <Button
              variant="ghost"
              size="sm"
              nativeButton={false}
              render={<Link href="/performance" />}
            >
              Open Performance
            </Button>
          }
        >
          {analytics ? (
            <RecentThroughput runs={analytics.runs} />
          ) : (
            !analyticsError && <TableRowsSkeleton rows={4} />
          )}
        </ChartCard>

        <section aria-labelledby="recent-title" className="flex flex-col gap-3">
          <div className="flex items-center justify-between gap-4">
            <h2 id="recent-title" className="text-sm font-medium">
              Recent runs
            </h2>
            <Button
              variant="ghost"
              size="sm"
              nativeButton={false}
              render={<Link href="/benchmarks" />}
            >
              View results
            </Button>
          </div>
          {jobs ? (
            <BenchmarkHistory jobs={jobs} workspace={workspace} />
          ) : (
            !jobsError && <TableRowsSkeleton rows={4} />
          )}
        </section>
      </div>
    </div>
  );
}
