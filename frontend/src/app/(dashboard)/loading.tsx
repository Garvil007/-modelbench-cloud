import { ChartSkeleton } from "@/components/data-display/loading-state";
import { Skeleton } from "@/components/ui/skeleton";

export default function Loading() {
  return (
    <div role="status" aria-label="Loading" className="flex flex-col gap-6 p-6">
      <Skeleton className="h-8 w-56" />
      <ChartSkeleton />
    </div>
  );
}
