"use client";

import { useState } from "react";
import { CircleAlert, Download, Info, TriangleAlert } from "lucide-react";
import { errorMessage, useApi } from "@/hooks/use-api";
import { downloadReport } from "@/lib/report-download";
import {
  formatDateTime,
  type ReportDetail,
  type ReportFormat,
  type ReportObservation,
  type ReportSection,
  type Verdict,
} from "@/lib/report-types";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { ErrorNote } from "@/components/evaluation/shared";
import { DemoBadge } from "@/components/reports/demo-badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const FORMATS: { format: ReportFormat; hint: string }[] = [
  { format: "pdf", hint: "Formatted report to share" },
  { format: "json", hint: "Full configuration and results" },
  { format: "csv", hint: "Each request and the aggregate metrics" },
];

const SEVERITY_ICONS = {
  critical: { icon: CircleAlert, label: "Critical", className: "text-destructive" },
  warning: { icon: TriangleAlert, label: "Warning", className: "text-foreground" },
  info: { icon: Info, label: "Info", className: "text-muted-foreground" },
} as const;

const VERDICT_LABELS: Record<Verdict, string> = {
  better: "Better",
  worse: "Worse",
  similar: "Similar",
};

export function ReportDetails({ reportId }: { reportId: string }) {
  const { data: report, error } = useApi<ReportDetail>(`/api/v1/reports/${reportId}`);
  if (error) return <ErrorNote>{error}</ErrorNote>;
  if (!report) return <TableRowsSkeleton rows={6} />;

  return (
    <article aria-label="Report details" className="flex flex-col gap-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold break-words">{report.title}</h2>
            {report.is_demo && <DemoBadge />}
          </div>
          <p className="text-sm text-muted-foreground">
            Generated {formatDateTime(report.created_at)}
          </p>
        </div>
        <DownloadButtons report={report} />
      </header>

      {report.is_demo && (
        <ErrorNote>
          This report holds demo data. These are not real benchmark measurements.
        </ErrorNote>
      )}

      <Observations observations={report.observations} />
      <div className="grid gap-4 lg:grid-cols-2 2xl:grid-cols-3">
        {report.sections.map((section) => (
          <Section key={section.title} section={section} />
        ))}
      </div>
      <Comparison report={report} />
      <Card>
        <CardHeader>
          <CardTitle>How to read these numbers</CardTitle>
        </CardHeader>
        <CardContent>
          <ul className="flex list-disc flex-col gap-1.5 pl-4 text-sm text-muted-foreground">
            {report.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </CardContent>
      </Card>
    </article>
  );
}

function DownloadButtons({ report }: { report: ReportDetail }) {
  const [pending, setPending] = useState<ReportFormat | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleDownload(format: ReportFormat) {
    setPending(format);
    setError(null);
    try {
      await downloadReport(report, format);
    } catch (err) {
      setError(errorMessage(err, "The download failed. Check that the API is running."));
    } finally {
      setPending(null);
    }
  }

  return (
    <div className="flex flex-col items-end gap-2">
      <div className="flex gap-2">
        {FORMATS.map(({ format, hint }) => (
          <Button
            key={format}
            variant={format === "pdf" ? "default" : "outline"}
            title={hint}
            disabled={pending !== null}
            aria-label={`Download ${format.toUpperCase()}`}
            onClick={() => void handleDownload(format)}
          >
            <Download />
            {pending === format ? "Preparing…" : format.toUpperCase()}
          </Button>
        ))}
      </div>
      {error && <ErrorNote>{error}</ErrorNote>}
    </div>
  );
}

function Section({ section }: { section: ReportSection }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{section.title}</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <dl className="flex flex-col divide-y text-sm">
          {section.rows.map((row) => (
            <div key={row.label} className="flex justify-between gap-4 py-1.5">
              <dt className="shrink-0 text-muted-foreground">{row.label}</dt>
              <dd className="min-w-0 text-right break-words tabular-nums">{row.value}</dd>
            </div>
          ))}
        </dl>
        {section.note && <p className="text-xs text-muted-foreground">{section.note}</p>}
      </CardContent>
    </Card>
  );
}

function Observations({ observations }: { observations: ReportObservation[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Key observations</CardTitle>
      </CardHeader>
      <CardContent>
        <ul className="flex flex-col gap-4">
          {observations.map((item) => {
            const { icon: Icon, label, className } = SEVERITY_ICONS[item.severity];
            return (
              <li key={item.title} className="flex gap-3 text-sm">
                <Icon aria-label={label} className={`mt-0.5 size-4 shrink-0 ${className}`} />
                <div className="flex min-w-0 flex-col gap-1">
                  <p className="font-medium">{item.title}</p>
                  <p>{item.detail}</p>
                  {item.recommendations.length > 0 && (
                    <ul className="list-disc pl-4">
                      {item.recommendations.map((advice) => (
                        <li key={advice}>{advice}</li>
                      ))}
                    </ul>
                  )}
                  {item.caveat && (
                    <p className="text-xs text-muted-foreground">{item.caveat}</p>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      </CardContent>
    </Card>
  );
}

function Comparison({ report }: { report: ReportDetail }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Comparison with baseline</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3 text-sm">
        <p>{report.baseline_note}</p>
        {report.baseline_label && (
          <>
            <p className="text-muted-foreground">Baseline: {report.baseline_label}</p>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Metric</TableHead>
                  <TableHead className="text-right">Baseline</TableHead>
                  <TableHead className="text-right">This run</TableHead>
                  <TableHead className="text-right">Change</TableHead>
                  <TableHead className="text-right">Result</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {report.comparison.map((row) => (
                  <TableRow key={row.label} className="tabular-nums">
                    <TableCell>{row.label}</TableCell>
                    <TableCell className="text-right">{row.baseline}</TableCell>
                    <TableCell className="text-right">{row.current}</TableCell>
                    <TableCell className="text-right">{row.change}</TableCell>
                    <TableCell className="text-right font-medium">
                      {row.verdict ? VERDICT_LABELS[row.verdict] : "–"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            <p className="text-xs text-muted-foreground">
              Changes within 5% are shown as similar.
              {report.baseline_differences.length > 0 &&
                ` Settings that differ: ${report.baseline_differences.join("; ")}.`}
            </p>
          </>
        )}
      </CardContent>
    </Card>
  );
}
