import { ApiError, type ApiEnvelope } from "@/lib/api-client";
import { env } from "@/lib/env";
import type { ReportFormat, ReportSummary } from "@/lib/report-types";

/** Fetches the file first, so a failure can be shown instead of saved. */
export async function downloadReport(
  report: Pick<ReportSummary, "id" | "file_name">,
  format: ReportFormat
): Promise<void> {
  const response = await fetch(
    `${env.apiUrl}/api/v1/reports/${report.id}/download?format=${format}`
  );
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ApiEnvelope<null> | null;
    throw new ApiError(
      body?.error ?? `Download failed: ${response.status}`,
      response.status
    );
  }

  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `${report.file_name}.${format}`;
  link.click();
  // Some browsers start the download after click() returns.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
