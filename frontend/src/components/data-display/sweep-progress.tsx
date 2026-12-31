import { JobStatus } from "@/components/data-display/job-status";
import { ResumedNote } from "@/components/data-display/resumed-note";
import { ErrorNote } from "@/components/evaluation/shared";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { TERMINAL_STATUSES, type BenchmarkJobStatus } from "@/lib/benchmark-types";
import { canRepeat } from "@/lib/rerun";

/** Progress of a run made of several steps: concurrency levels or methods. */
export function SweepProgress({
  title,
  status,
  steps,
  current,
  error,
  attempt,
  isStarting,
  onCancel,
  onRepeat,
}: {
  title: string;
  status: BenchmarkJobStatus;
  steps: string[];
  current: string | null;
  error: string | null;
  attempt: number;
  /** Another run is being started, so a second click must do nothing. */
  isStarting: boolean;
  onCancel: () => void;
  onRepeat: () => void;
}) {
  const isRunning = !TERMINAL_STATUSES.includes(status);
  return (
    <section aria-label="Live progress">
      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <CardTitle>{title}</CardTitle>
          <div className="flex items-center gap-2">
            <JobStatus status={status} />
            {isRunning && (
              <Button variant="outline" size="sm" onClick={onCancel}>
                Cancel
              </Button>
            )}
            {canRepeat({ status }) && (
              <Button
                variant="outline"
                size="sm"
                disabled={isStarting}
                onClick={onRepeat}
              >
                Run again
              </Button>
            )}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <ol className="flex flex-wrap gap-2 text-sm">
            {steps.map((step) => {
              const isCurrent = isRunning && step === current;
              return (
                <li
                  key={step}
                  aria-current={isCurrent ? "step" : undefined}
                  className={`rounded-md border px-2.5 py-1 tabular-nums ${isCurrent ? "border-primary bg-accent font-medium" : "text-muted-foreground"}`}
                >
                  {step}
                </li>
              );
            })}
          </ol>
          <ResumedNote attempt={attempt} />
          {error && <ErrorNote>{error}</ErrorNote>}
        </CardContent>
      </Card>
    </section>
  );
}
