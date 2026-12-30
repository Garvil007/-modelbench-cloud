"use client";

import { useEffect, useRef, useState } from "react";
import { PageHeader } from "@/components/layout/page-header";
import { ReportDetails } from "@/components/reports/report-details";
import { ReportForm } from "@/components/reports/report-form";
import { ReportHistory } from "@/components/reports/report-list";

export default function ReportsPage() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const detailsRef = useRef<HTMLDivElement>(null);

  // The details open below the list, which can be off screen.
  useEffect(() => {
    if (selectedId) detailsRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [selectedId]);

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Reports"
        description="Turn a completed benchmark into a report to read, share or export."
      />

      <div className="flex flex-col gap-8 px-4 pb-6 sm:px-6">
        <ReportForm
          onCreated={(report) => {
            setSelectedId(report.id);
            setReloadKey((current) => current + 1);
          }}
        />
        <ReportHistory
          selectedId={selectedId}
          reloadKey={reloadKey}
          onSelect={setSelectedId}
        />
        {selectedId && (
          <div ref={detailsRef} className="scroll-mt-4 border-t pt-6">
            <ReportDetails key={selectedId} reportId={selectedId} />
          </div>
        )}
      </div>
    </div>
  );
}
