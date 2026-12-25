import { cn } from "@/lib/utils";

interface ChartCardProps {
  title: string;
  description?: string;
  isDemo?: boolean;
  children: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}

export function ChartCard({
  title,
  description,
  isDemo,
  children,
  action,
  className,
}: ChartCardProps) {
  return (
    <div className={cn("flex flex-col gap-4 rounded-lg border border-border bg-card p-5", className)}>
      <div className="flex items-start justify-between gap-4">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2">
            <h3 className="text-sm font-medium">{title}</h3>
            {isDemo ? (
              <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground">
                Demo data
              </span>
            ) : null}
          </div>
          {description ? (
            <p className="text-xs text-muted-foreground">{description}</p>
          ) : null}
        </div>
        {action}
      </div>
      {children}
    </div>
  );
}
