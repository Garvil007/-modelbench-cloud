import Link from "next/link";
import { CheckCircle2, Circle } from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";

/** The way from an empty workspace to a first report. Hidden once it is done. */
export function SetupChecklist({
  hasModel,
  hasEngine,
  hasRun,
  hasReport,
}: {
  hasModel: boolean;
  hasEngine: boolean;
  hasRun: boolean;
  hasReport: boolean;
}) {
  const steps = [
    {
      isDone: hasModel,
      href: "/models",
      title: "Register a model",
      detail: "Find it on Hugging Face from the Model Registry.",
    },
    {
      isDone: hasEngine,
      href: "/settings",
      title: "Add an inference engine",
      detail: "Transformers in the worker, or your vLLM, SGLang or llama.cpp server.",
    },
    {
      isDone: hasRun,
      href: "/benchmarks",
      title: "Run a benchmark",
      detail: "Measure latency, time to first token and throughput.",
    },
    {
      isDone: hasReport,
      href: "/reports",
      title: "Create a report",
      detail: "Read, compare and export what was measured.",
    },
  ];
  if (steps.every((step) => step.isDone)) return null;
  const next = steps.find((step) => !step.isDone);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Get started</CardTitle>
        <CardDescription>
          {steps.filter((step) => step.isDone).length} of {steps.length} steps done
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ol className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {steps.map((step) => {
            const Icon = step.isDone ? CheckCircle2 : Circle;
            return (
              <li key={step.href}>
                <Link
                  href={step.href}
                  className={`flex h-full gap-2.5 rounded-lg border p-3 outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring ${step === next ? "border-primary" : ""}`}
                >
                  <Icon
                    aria-hidden
                    className={`mt-0.5 h-4 w-4 shrink-0 ${step.isDone ? "text-emerald-600 dark:text-emerald-400" : "text-muted-foreground"}`}
                  />
                  <span className="flex flex-col gap-0.5">
                    <span className="text-sm font-medium">
                      {step.title}
                      {step.isDone && <span className="sr-only"> (done)</span>}
                    </span>
                    <span className="text-xs text-muted-foreground">{step.detail}</span>
                  </span>
                </Link>
              </li>
            );
          })}
        </ol>
      </CardContent>
    </Card>
  );
}
