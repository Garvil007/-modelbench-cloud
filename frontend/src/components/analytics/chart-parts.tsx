import { Symbols, type SymbolType } from "recharts";
import { LineChart as LineChartIcon } from "lucide-react";
import { ChartCard } from "@/components/data-display/chart-card";
import { EmptyState } from "@/components/data-display/empty-state";
import { seriesColor } from "@/lib/analytics";

// Recharts has seven shapes, so the eighth slot repeats the first one. Their
// colors, blue and red, stay distinct for color-blind readers.
const SHAPES: SymbolType[] = ["circle", "square", "triangle", "diamond", "star", "wye", "cross"];

export function seriesShape(slot: number | undefined): SymbolType {
  return SHAPES[((slot ?? 1) - 1) % SHAPES.length];
}

export const CHART_HEIGHT = 280;
export const AXIS_PROPS = {
  stroke: "var(--border)",
  tick: { fill: "var(--muted-foreground)", fontSize: 12 },
  tickLine: false,
} as const;

/** A chart card that explains itself when there is nothing to plot. */
export function AnalyticsChart({
  title,
  description,
  emptyReason,
  children,
}: {
  title: string;
  description: string;
  /** Set when no run has the needed data; says how to get it. */
  emptyReason: string | null;
  children: React.ReactNode;
}) {
  return (
    <ChartCard title={title} description={description} className="min-w-0">
      {emptyReason ? (
        <EmptyState icon={LineChartIcon} title="Nothing to plot" description={emptyReason} />
      ) : (
        children
      )}
    </ChartCard>
  );
}

export function TooltipBox({
  title,
  rows,
}: {
  title: string;
  rows: { key: string; color: string; value: string; label: string }[];
}) {
  return (
    <div className="max-w-80 rounded-md border bg-popover p-2.5 text-xs text-popover-foreground shadow-md">
      <p className="mb-1.5 text-muted-foreground">{title}</p>
      <ul className="flex flex-col gap-1">
        {rows.map((row) => (
          <li key={row.key} className="flex items-baseline gap-2">
            <span
              aria-hidden
              className="h-0.5 w-3 shrink-0 self-center rounded"
              style={{ background: row.color }}
            />
            <span className="font-semibold whitespace-nowrap">{row.value}</span>
            <span className="text-muted-foreground">{row.label}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function GroupLegend({
  groups,
  slots,
  withShapes = false,
}: {
  groups: string[];
  slots: Map<string, number>;
  /** For scatter charts, where each group also has its own shape. */
  withShapes?: boolean;
}) {
  const colored = groups.filter((group) => slots.has(group));
  const rest = groups.length - colored.length;
  if (groups.length < 2) return null;
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {colored.map((group) => (
        <LegendItem
          key={group}
          color={seriesColor(slots.get(group))}
          shape={withShapes ? seriesShape(slots.get(group)) : "square"}
          label={group}
        />
      ))}
      {rest > 0 && (
        <LegendItem
          color={seriesColor(undefined)}
          shape={withShapes ? seriesShape(undefined) : "square"}
          label={`${rest} more in gray. Filter to give them colors.`}
        />
      )}
    </ul>
  );
}

function LegendItem({
  color,
  shape,
  label,
}: {
  color: string;
  shape: SymbolType;
  label: string;
}) {
  return (
    <li className="flex items-center gap-1.5">
      <svg aria-hidden width={12} height={12} className="shrink-0">
        <Symbols type={shape} cx={6} cy={6} size={64} fill={color} />
      </svg>
      {label}
    </li>
  );
}
