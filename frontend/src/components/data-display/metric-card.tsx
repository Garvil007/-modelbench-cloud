import { type LucideIcon, Minus, TrendingDown, TrendingUp } from "lucide-react";
import { cn } from "@/lib/utils";

interface MetricCardProps {
  label: string;
  value: string;
  icon?: LucideIcon;
  trend?: { direction: "up" | "down" | "flat"; label: string };
  isDemo?: boolean;
}

const trendConfig = {
  up: { icon: TrendingUp, className: "text-emerald-600 dark:text-emerald-400" },
  down: { icon: TrendingDown, className: "text-red-600 dark:text-red-400" },
  flat: { icon: Minus, className: "text-muted-foreground" },
};

export function MetricCard({ label, value, icon: Icon, trend, isDemo }: MetricCardProps) {
  const Trend = trend ? trendConfig[trend.direction] : null;

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border bg-card p-4 transition-colors hover:border-foreground/15">
      <div className="flex items-center justify-between">
        <span className="text-sm text-muted-foreground">{label}</span>
        {Icon ? <Icon className="h-4 w-4 text-muted-foreground" /> : null}
      </div>
      <div className="flex items-end justify-between gap-2">
        <span className="text-2xl font-semibold tracking-tight">{value}</span>
        {isDemo ? (
          <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
            Demo data
          </span>
        ) : null}
      </div>
      {Trend ? (
        <div className={cn("flex items-center gap-1 text-xs", Trend.className)}>
          <Trend.icon className="h-3.5 w-3.5" />
          <span>{trend!.label}</span>
        </div>
      ) : null}
    </div>
  );
}
