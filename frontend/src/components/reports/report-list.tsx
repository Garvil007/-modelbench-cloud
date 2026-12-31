"use client";

import { useDeferredValue, useState } from "react";
import { FileText } from "lucide-react";
import { useHeldApi } from "@/hooks/use-api";
import { QUANTIZATION_METHOD_LABELS } from "@/lib/quantization-types";
import { formatDateTime, type ReportList as ReportPage } from "@/lib/report-types";
import { EmptyState } from "@/components/data-display/empty-state";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { ErrorNote, Field, Pager, Select } from "@/components/evaluation/shared";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const PAGE_SIZE = 10;

const NO_FILTERS = {
  search: "",
  engine_type: "",
  quantization: "",
  is_demo: "",
  days: "",
};
type Filters = typeof NO_FILTERS;

const FILTER_OPTIONS: {
  key: Exclude<keyof Filters, "search">;
  label: string;
  any: string;
  options: [value: string, label: string][];
}[] = [
  {
    key: "engine_type",
    label: "Engine type",
    any: "All engines",
    options: [
      ["transformers", "Transformers"],
      ["vllm", "vLLM"],
      ["sglang", "SGLang"],
      ["llamacpp", "llama.cpp"],
    ],
  },
  {
    key: "quantization",
    label: "Quantization",
    any: "All methods",
    options: Object.entries(QUANTIZATION_METHOD_LABELS),
  },
  {
    key: "is_demo",
    label: "Data",
    any: "All data",
    options: [
      ["false", "Measured only"],
      ["true", "Demo only"],
    ],
  },
  {
    key: "days",
    label: "Generated",
    any: "Any time",
    options: [
      ["7", "Last 7 days"],
      ["30", "Last 30 days"],
      ["90", "Last 90 days"],
    ],
  },
];

function buildPath(filters: Filters, page: number, reloadKey: number): string {
  const active = Object.entries(filters)
    .map(([key, value]) => [key, value.trim()])
    .filter(([, value]) => value);
  const query = new URLSearchParams([
    ...active,
    ["skip", String(page * PAGE_SIZE)],
    ["limit", String(PAGE_SIZE)],
  ]);
  // The fragment is not sent. It only makes the path new, so the list reloads.
  return `/api/v1/reports?${query}#${reloadKey}`;
}

export function ReportHistory({
  selectedId,
  reloadKey,
  onSelect,
}: {
  selectedId: string | null;
  reloadKey: number;
  onSelect: (id: string) => void;
}) {
  const [filters, setFilters] = useState(NO_FILTERS);
  const [page, setPage] = useState(0);
  const path = useDeferredValue(buildPath(filters, page, reloadKey));
  const { data, error, isLoading } = useHeldApi<ReportPage>(path);
  const hasFilters = Object.values(filters).some((value) => value.trim());

  function setFilter(key: keyof Filters, value: string) {
    setFilters((current) => ({ ...current, [key]: value }));
    setPage(0);
  }

  return (
    <section aria-label="Report history" className="flex flex-col gap-4">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-6">
        <div className="sm:col-span-2">
          <Field label="Search" htmlFor="report-search">
            <Input
              id="report-search"
              type="search"
              value={filters.search}
              maxLength={200}
              placeholder="Title, model, engine or benchmark ID"
              onChange={(event) => setFilter("search", event.target.value)}
            />
          </Field>
        </div>
        {FILTER_OPTIONS.map(({ key, label, any, options }) => (
          <Field key={key} label={label} htmlFor={`report-${key}`}>
            <Select
              id={`report-${key}`}
              value={filters[key]}
              onChange={(event) => setFilter(key, event.target.value)}
            >
              <option value="">{any}</option>
              {options.map(([value, text]) => (
                <option key={value} value={value}>
                  {text}
                </option>
              ))}
            </Select>
          </Field>
        ))}
      </div>

      {error && <ErrorNote>{error}</ErrorNote>}
      {!data && !error && <TableRowsSkeleton rows={4} />}
      {data?.items.length === 0 && (
        <EmptyState
          icon={FileText}
          title={hasFilters ? "No matching reports" : "No reports yet"}
          description={
            hasFilters
              ? "Change the search or filters to see more reports."
              : "Generate a report from a completed benchmark above."
          }
        />
      )}
      {data && data.items.length > 0 && (
        <div aria-busy={isLoading} className="flex flex-col gap-3">
          <ReportTable reports={data.items} selectedId={selectedId} onSelect={onSelect} />
          <Pager page={page} pageSize={PAGE_SIZE} total={data.total} onChange={setPage} />
        </div>
      )}
    </section>
  );
}

function ReportTable({
  reports,
  selectedId,
  onSelect,
}: {
  reports: ReportPage["items"];
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <div className="rounded-lg border">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Report</TableHead>
            <TableHead>Engine</TableHead>
            <TableHead>Quantization</TableHead>
            <TableHead>Hardware</TableHead>
            <TableHead>Benchmark completed</TableHead>
            <TableHead>Generated</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {reports.map((report) => (
            <TableRow
              key={report.id}
              data-state={report.id === selectedId ? "selected" : undefined}
            >
              <TableCell className="max-w-96">
                <Button
                  variant="link"
                  className="h-auto max-w-full shrink justify-start p-0"
                  aria-pressed={report.id === selectedId}
                  title={report.title}
                  onClick={() => onSelect(report.id)}
                >
                  <span className="truncate">{report.title}</span>
                </Button>
                <div className="flex items-center gap-2">
                  {report.is_demo && <DemoBadge />}
                  <span className="truncate text-xs text-muted-foreground">
                    {report.model}
                  </span>
                </div>
              </TableCell>
              <TableCell>{report.engine}</TableCell>
              <TableCell>{report.quantization?.toUpperCase() ?? "Not specified"}</TableCell>
              <TableCell>{report.hardware}</TableCell>
              <TableCell>{formatDateTime(report.benchmark_completed_at)}</TableCell>
              <TableCell>{formatDateTime(report.created_at)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}
