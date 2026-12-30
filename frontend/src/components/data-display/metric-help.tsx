"use client";

import { Info } from "lucide-react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { METRIC_HELP } from "@/lib/metric-help";

export function MetricHelp({
  label,
  metric,
}: {
  label: string;
  metric: keyof typeof METRIC_HELP;
}) {
  return (
    <Tooltip>
      <TooltipTrigger
        type="button"
        aria-label={`${label}: ${METRIC_HELP[metric]}`}
        className="inline-flex rounded-sm align-middle text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      >
        <Info aria-hidden className="h-3.5 w-3.5" />
      </TooltipTrigger>
      <TooltipContent>{METRIC_HELP[metric]}</TooltipContent>
    </Tooltip>
  );
}
