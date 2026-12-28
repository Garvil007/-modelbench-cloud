import { Button } from "@/components/ui/button";
import { Field, Select } from "@/components/evaluation/shared";
import {
  distinctValues,
  FILTER_KEYS,
  FILTER_LABELS,
  GROUP_KEYS,
  GROUP_LABELS,
  MEMORY_METRICS,
  type FilterKey,
  type Filters,
  type MemoryMetric,
} from "@/lib/analytics";
import type { AnalyticsRun, GroupBy } from "@/lib/analytics-types";

export const DATE_RANGES = [
  { value: "7", label: "Last 7 days" },
  { value: "30", label: "Last 30 days" },
  { value: "90", label: "Last 90 days" },
  { value: "", label: "All time" },
];

export function FilterBar({
  runs,
  days,
  onDaysChange,
  filters,
  onFiltersChange,
  groupBy,
  onGroupByChange,
  memoryMetric,
  onMemoryMetricChange,
}: {
  /** Every loaded run, so options do not vanish as filters are applied. */
  runs: AnalyticsRun[];
  days: string;
  onDaysChange: (days: string) => void;
  filters: Filters;
  onFiltersChange: (filters: Filters) => void;
  groupBy: GroupBy;
  onGroupByChange: (groupBy: GroupBy) => void;
  memoryMetric: MemoryMetric;
  onMemoryMetricChange: (metric: MemoryMetric) => void;
}) {
  const hasFilters = FILTER_KEYS.some((key) => filters[key]);

  function optionsFor(key: FilterKey): string[] {
    const values = distinctValues(runs, key);
    const current = filters[key];
    // A narrower date range can drop the chosen value; keep it visible so it can be cleared.
    return current && !values.includes(current) ? [current, ...values] : values;
  }

  return (
    <div className="flex flex-col gap-3 rounded-lg border bg-card p-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
        <Field label="Date range" htmlFor="filter-days">
          <Select
            id="filter-days"
            value={days}
            onChange={(event) => onDaysChange(event.target.value)}
          >
            {DATE_RANGES.map(({ value, label }) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </Select>
        </Field>
        {FILTER_KEYS.map((key) => (
          <Field key={key} label={FILTER_LABELS[key]} htmlFor={`filter-${key}`}>
            <Select
              id={`filter-${key}`}
              value={filters[key] ?? ""}
              onChange={(event) =>
                onFiltersChange({ ...filters, [key]: event.target.value || undefined })
              }
            >
              <option value="">All</option>
              {optionsFor(key).map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </Select>
          </Field>
        ))}
      </div>
      <div className="flex flex-wrap items-end gap-3 border-t pt-3">
        <Field label="Compare by" htmlFor="compare-by">
          <Select
            id="compare-by"
            value={groupBy}
            onChange={(event) => onGroupByChange(event.target.value as GroupBy)}
          >
            {GROUP_KEYS.map((key) => (
              <option key={key} value={key}>
                {GROUP_LABELS[key]}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Memory measure" htmlFor="memory-metric">
          <Select
            id="memory-metric"
            value={memoryMetric}
            onChange={(event) => onMemoryMetricChange(event.target.value as MemoryMetric)}
          >
            {Object.entries(MEMORY_METRICS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </Select>
        </Field>
        {hasFilters && (
          <Button variant="outline" size="lg" onClick={() => onFiltersChange({})}>
            Clear filters
          </Button>
        )}
      </div>
    </div>
  );
}
