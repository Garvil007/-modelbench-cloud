"use client";

import { useState } from "react";
import { CircleAlert, Info, TriangleAlert, type LucideIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Insight, InsightCheck } from "@/lib/analytics-types";
import { cn } from "@/lib/utils";

const COLLAPSED_COUNT = 3;

const SEVERITY: Record<Insight["severity"], { icon: LucideIcon; label: string; className: string }> =
  {
    critical: { icon: CircleAlert, label: "Critical", className: "text-destructive" },
    warning: {
      icon: TriangleAlert,
      label: "Warning",
      className: "text-amber-700 dark:text-amber-400",
    },
    info: { icon: Info, label: "Info", className: "text-primary" },
  };

const CHECK_LABELS: Record<InsightCheck["status"], string> = {
  triggered: "Finding",
  clear: "Within limits",
  not_measured: "Not measured",
};

function InsightCard({
  insight,
  onShowRuns,
}: {
  insight: Insight;
  onShowRuns: (runIds: string[]) => void;
}) {
  const { icon: Icon, label, className } = SEVERITY[insight.severity];
  const runCount = insight.run_ids.length;
  return (
    <article className="flex flex-col gap-3 rounded-lg border p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-col gap-1">
          <span className={cn("flex items-center gap-1.5 text-xs font-medium", className)}>
            <Icon className="size-4" aria-hidden />
            {label}
          </span>
          <h3 className="text-sm font-semibold">{insight.title}</h3>
          <p className="text-xs text-muted-foreground">{insight.subject}</p>
        </div>
        <Button variant="outline" size="sm" onClick={() => onShowRuns(insight.run_ids)}>
          {runCount === 1 ? "Show this run" : `Show these ${runCount} runs`}
        </Button>
      </div>
      <p className="text-sm">{insight.explanation}</p>
      <dl className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
        {insight.evidence.map(({ label: name, value, threshold }) => (
          <div key={name}>
            <dt className="text-xs text-muted-foreground">{name}</dt>
            <dd className="font-medium">
              {value}
              {threshold && (
                <span className="ml-1 text-xs font-normal text-muted-foreground">
                  (limit {threshold})
                </span>
              )}
            </dd>
          </div>
        ))}
      </dl>
      <div>
        <h4 className="text-xs font-medium text-muted-foreground">What to investigate</h4>
        <ul className="mt-1 list-disc pl-5 text-sm">
          {insight.recommendations.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      </div>
      {insight.caveat && <p className="text-xs text-muted-foreground">{insight.caveat}</p>}
    </article>
  );
}

export function InsightsPanel({
  insights,
  checks,
  onShowRuns,
}: {
  insights: Insight[];
  checks: InsightCheck[];
  onShowRuns: (runIds: string[]) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const visible = expanded ? insights : insights.slice(0, COLLAPSED_COUNT);
  const unmeasured = checks.filter((check) => check.status === "not_measured").length;
  return (
    <section aria-label="Optimization insights" className="flex flex-col gap-3 rounded-lg border bg-card p-5">
      <div className="flex flex-col gap-1">
        <h2 className="text-sm font-medium">Optimization insights</h2>
        <p className="text-xs text-muted-foreground">
          Fixed rules applied to the measurements of the runs in view. The limits are rules of
          thumb for interactive use.
        </p>
      </div>
      {insights.length === 0 && (
        <p className="text-sm">
          No limit was exceeded in the {checks.length - unmeasured} checks that had data.
        </p>
      )}
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(20rem,100%),1fr))] gap-3">
        {visible.map((insight) => (
          <InsightCard
            key={`${insight.rule}-${insight.run_ids[0]}`}
            insight={insight}
            onShowRuns={onShowRuns}
          />
        ))}
      </div>
      {insights.length > COLLAPSED_COUNT && (
        <Button variant="outline" className="w-fit" onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show fewer" : `Show all ${insights.length} insights`}
        </Button>
      )}
      <details className="text-sm">
        <summary className="cursor-pointer text-muted-foreground">
          What was checked{unmeasured > 0 && ` (${unmeasured} not measured)`}
        </summary>
        <ul className="mt-2 flex flex-col gap-1.5">
          {checks.map((check) => (
            <li key={check.rule}>
              <span className="font-medium">{check.label}:</span> {CHECK_LABELS[check.status]}.{" "}
              <span className="text-muted-foreground">{check.detail}</span>
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
