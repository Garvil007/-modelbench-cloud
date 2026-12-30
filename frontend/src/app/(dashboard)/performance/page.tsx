"use client";

import { useState } from "react";
import { LineChart } from "lucide-react";
import { GroupLegend } from "@/components/analytics/chart-parts";
import { ComparisonView } from "@/components/analytics/comparison-view";
import { FilterBar } from "@/components/analytics/filter-bar";
import { InsightsPanel } from "@/components/analytics/insights-panel";
import { ScalingCharts, TrendCharts } from "@/components/analytics/line-charts";
import { QualityChart } from "@/components/analytics/quality-chart";
import { QuantizationView } from "@/components/analytics/quantization-view";
import { RunPicker } from "@/components/analytics/run-picker";
import { EmptyState } from "@/components/data-display/empty-state";
import { ChartSkeleton } from "@/components/data-display/loading-state";
import { ErrorNote } from "@/components/evaluation/shared";
import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useHeldApi } from "@/hooks/use-api";
import {
  applyFilters,
  assignSlots,
  bestRun,
  configLabel,
  distinctValues,
  formatMetric,
  METRICS,
  type Filters,
  type MemoryMetric,
  type MetricKey,
} from "@/lib/analytics";
import type {
  AnalyticsRun,
  AnalyticsRunList,
  ComparisonResult,
  GroupBy,
} from "@/lib/analytics-types";
import { cn } from "@/lib/utils";
import { DemoBadge } from "@/components/reports/demo-badge";

const RUN_LIMIT = 1000;
const DEFAULT_DAYS = "90";
const NO_SELECTION: ReadonlySet<string> = new Set();

const BEST_TILES: { metric: MetricKey; label: string; better: "higher" | "lower" }[] = [
  { metric: "throughput_tokens_per_sec", label: "Highest throughput", better: "higher" },
  { metric: "latency_p95_ms", label: "Lowest P95 latency", better: "lower" },
  { metric: "ttft_p95_ms", label: "Lowest TTFT P95", better: "lower" },
];

function Tile({
  label,
  value,
  note,
  isDemo = false,
}: {
  label: string;
  value: string;
  note: string;
  isDemo?: boolean;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1 rounded-lg border bg-card p-4">
      <span className="text-sm text-muted-foreground">{label}</span>
      <span className="flex flex-wrap items-center gap-2 text-2xl font-semibold tracking-tight">
        {value}
        {isDemo && <DemoBadge />}
      </span>
      <span className="text-xs text-muted-foreground">{note}</span>
    </div>
  );
}

function SummaryTiles({ runs }: { runs: AnalyticsRun[] }) {
  const setups = new Set(runs.map(configLabel)).size;
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <Tile
        label="Runs in view"
        value={String(runs.length)}
        note={`${setups} ${setups === 1 ? "configuration" : "configurations"}`}
      />
      {BEST_TILES.map(({ metric, label, better }) => {
        const best = bestRun(runs, metric, better);
        return (
          <Tile
            key={metric}
            label={label}
            value={formatMetric(metric, best?.[metric])}
            isDemo={best?.is_demo}
            note={
              best
                ? `${configLabel(best)}, concurrency ${best.concurrency}`
                : `${METRICS[metric].label} was not measured`
            }
          />
        );
      })}
    </div>
  );
}

function Analysis({
  runs,
  allRuns,
  groupBy,
  memoryMetric,
  onShowRuns,
}: {
  runs: AnalyticsRun[];
  allRuns: AnalyticsRun[];
  groupBy: GroupBy;
  memoryMetric: MemoryMetric;
  onShowRuns: (runIds: string[]) => void;
}) {
  const {
    data: result,
    error,
    isLoading,
  } = useHeldApi<ComparisonResult>(
    "/api/v1/analytics/compare",
    JSON.stringify({ run_ids: runs.map((run) => run.id), group_by: groupBy })
  );
  const groups = distinctValues(runs, groupBy);
  const slots = assignSlots(distinctValues(allRuns, groupBy), groups);
  const scope = { runs, groupBy, slots };
  const legend = <GroupLegend groups={groups} slots={slots} />;
  const heldStyle = cn("transition-opacity", isLoading && "opacity-60");

  return (
    <>
      <SummaryTiles runs={runs} />
      {error && <ErrorNote>{error}</ErrorNote>}
      {!result && isLoading && <ChartSkeleton />}
      {result && (
        <div className={heldStyle} aria-busy={isLoading}>
          <InsightsPanel
            insights={result.insights}
            checks={result.checks}
            onShowRuns={onShowRuns}
          />
        </div>
      )}
      <Tabs defaultValue="trends" className="gap-4">
        <TabsList className="max-w-full justify-start overflow-x-auto">
          <TabsTrigger value="trends">Trends</TabsTrigger>
          <TabsTrigger value="compare">Compare</TabsTrigger>
          <TabsTrigger value="scaling">Scaling</TabsTrigger>
          <TabsTrigger value="quantization">Quantization</TabsTrigger>
          <TabsTrigger value="quality">Quality</TabsTrigger>
        </TabsList>
        <TabsContent value="trends" className="flex flex-col gap-3">
          {legend}
          <TrendCharts {...scope} memoryMetric={memoryMetric} />
        </TabsContent>
        <TabsContent value="compare" className={heldStyle}>
          {result && result.groups.length > 0 && (
            <ComparisonView result={result} slots={slots} memoryMetric={memoryMetric} />
          )}
        </TabsContent>
        <TabsContent value="scaling" className="flex flex-col gap-3">
          {legend}
          <ScalingCharts {...scope} />
        </TabsContent>
        <TabsContent value="quantization">
          <QuantizationView runs={runs} memoryMetric={memoryMetric} />
        </TabsContent>
        <TabsContent value="quality">
          <QualityChart {...scope} />
        </TabsContent>
      </Tabs>
    </>
  );
}

/** Prefers a real GPU reading, then falls back to what the runs do have. */
function defaultMemoryMetric(runs: AnalyticsRun[]): MemoryMetric {
  const options: MemoryMetric[] = [
    "gpu_memory_percent",
    "gpu_memory_mb",
    "process_memory_mb",
  ];
  return options.find((metric) => runs.some((run) => run[metric] != null)) ?? options[0];
}

export default function PerformancePage() {
  const [days, setDays] = useState(DEFAULT_DAYS);
  const [filters, setFilters] = useState<Filters>({});
  const [groupBy, setGroupBy] = useState<GroupBy>("model");
  const [chosenMemory, setChosenMemory] = useState<MemoryMetric | null>(null);
  const [selected, setSelected] = useState(NO_SELECTION);
  const { data, error, isLoading } = useHeldApi<AnalyticsRunList>(
    `/api/v1/analytics/runs?limit=${RUN_LIMIT}${days && `&days=${days}`}`
  );

  const allRuns = data?.runs ?? [];
  const matching = applyFilters(allRuns, filters);
  const inScope = selected.size
    ? matching.filter((run) => selected.has(run.id))
    : matching;
  const memoryMetric = chosenMemory ?? defaultMemoryMetric(allRuns);
  const clearSelection = () => setSelected(NO_SELECTION);

  return (
    <div className="flex flex-1 flex-col gap-6 pb-6">
      <PageHeader
        title="Performance"
        description="Compare completed benchmark runs, follow trends and find what limits inference."
      />
      <div className="flex flex-col gap-4 px-4 pb-6 sm:px-6">
        <FilterBar
          runs={allRuns}
          days={days}
          onDaysChange={setDays}
          filters={filters}
          onFiltersChange={setFilters}
          groupBy={groupBy}
          onGroupByChange={setGroupBy}
          memoryMetric={memoryMetric}
          onMemoryMetricChange={setChosenMemory}
        />
        {error && <ErrorNote>{error}</ErrorNote>}
        {!data && isLoading && <ChartSkeleton />}
        {data && data.total > data.runs.length && (
          <p role="note" className="text-sm text-muted-foreground">
            Showing the latest {data.runs.length} of {data.total} runs. Choose a shorter
            date range to see every run in it.
          </p>
        )}
        {data && allRuns.length === 0 && (
          <EmptyState
            icon={LineChart}
            title="No completed runs in this period"
            description="Run a benchmark, load test or quantization comparison, or choose a longer date range."
          />
        )}
        {allRuns.length > 0 && (
          <div
            className={cn(
              "flex flex-col gap-4 transition-opacity",
              isLoading && "opacity-60"
            )}
            aria-busy={isLoading}
          >
            {matching.length > 0 && (
              <RunPicker
                runs={matching}
                selected={selected}
                onChange={setSelected}
                memoryMetric={memoryMetric}
              />
            )}
            {inScope.length > 0 ? (
              <Analysis
                runs={inScope}
                allRuns={allRuns}
                groupBy={groupBy}
                memoryMetric={memoryMetric}
                onShowRuns={(runIds) => setSelected(new Set(runIds))}
              />
            ) : (
              <div className="flex flex-col items-center gap-3">
                <div className="w-full">
                  <EmptyState
                    icon={LineChart}
                    title={
                      matching.length
                        ? "Your selected runs are hidden by the filters"
                        : "No runs match these filters"
                    }
                    description="Change the filters, or clear them to see every run."
                  />
                </div>
                {matching.length > 0 && (
                  <Button variant="outline" onClick={clearSelection}>
                    Clear selection
                  </Button>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
