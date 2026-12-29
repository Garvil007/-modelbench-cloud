import { apiRequest } from "@/lib/api-client";
import type { ReportFormat, ReportSummary } from "@/lib/report-types";

/** Fetches the file first, so a failure can be shown instead of saved. */
export async function downloadReport(
  report: Pick<ReportSummary, "id" | "file_name">,
  format: ReportFormat
): Promise<void> {
  const response = await apiRequest(
    `/api/v1/reports/${report.id}/download?format=${format}`
  );

  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `${report.file_name}.${format}`;
  link.click();
  // Some browsers start the download after click() returns.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
