import type { EngineType } from "@/lib/inference-types";

export type ReportFormat = "pdf" | "json" | "csv";
export type Verdict = "better" | "worse" | "similar";

export interface ReportCreate {
  job_id: string;
  baseline_job_id?: string;
  title?: string;
}

export interface ReportSummary {
  id: string;
  job_id: string;
  title: string;
  summary: string;
  created_at: string;
  is_demo: boolean;
  model: string;
  engine: string;
  engine_type: EngineType;
  quantization: string | null;
  hardware: string;
  benchmark_completed_at: string | null;
  has_baseline: boolean;
  /** Without the extension. */
  file_name: string;
}

export interface ReportList {
  items: ReportSummary[];
  total: number;
}

export interface ReportSection {
  title: string;
  rows: { label: string; value: string }[];
  note: string | null;
}

export interface ComparisonView {
  label: string;
  baseline: string;
  current: string;
  change: string;
  verdict: Verdict | null;
}

export interface ReportObservation {
  severity: "critical" | "warning" | "info";
  title: string;
  detail: string;
  recommendations: string[];
  caveat: string | null;
}

export interface ReportDetail extends ReportSummary {
  sections: ReportSection[];
  baseline_label: string | null;
  baseline_note: string;
  baseline_differences: string[];
  comparison: ComparisonView[];
  observations: ReportObservation[];
  notes: string[];
}

export function formatDateTime(value: string | null): string {
  if (!value) return "Not recorded";
  return new Date(value).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}
