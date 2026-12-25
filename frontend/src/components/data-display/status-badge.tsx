import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const statusBadgeVariants = cva(
  "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium",
  {
    variants: {
      status: {
        success: "bg-emerald-50 text-emerald-700 dark:bg-emerald-500/10 dark:text-emerald-400",
        warning: "bg-amber-50 text-amber-700 dark:bg-amber-500/10 dark:text-amber-400",
        error: "bg-red-50 text-red-700 dark:bg-red-500/10 dark:text-red-400",
        info: "bg-accent text-accent-foreground",
        neutral: "bg-muted text-muted-foreground",
        running: "bg-accent text-accent-foreground",
      },
    },
    defaultVariants: {
      status: "neutral",
    },
  }
);

const dotVariants = cva("h-1.5 w-1.5 rounded-full", {
  variants: {
    status: {
      success: "bg-emerald-500",
      warning: "bg-amber-500",
      error: "bg-red-500",
      info: "bg-primary",
      neutral: "bg-muted-foreground",
      running: "bg-primary animate-pulse",
    },
  },
  defaultVariants: {
    status: "neutral",
  },
});

interface StatusBadgeProps extends VariantProps<typeof statusBadgeVariants> {
  children: React.ReactNode;
  className?: string;
}

export function StatusBadge({ status, children, className }: StatusBadgeProps) {
  return (
    <span className={cn(statusBadgeVariants({ status }), className)}>
      <span className={dotVariants({ status })} />
      {children}
    </span>
  );
}
