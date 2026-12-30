import Link from "next/link";
import { Boxes, Download, Lock, Plus } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { HFModelSummary, RegisteredModel } from "@/lib/huggingface-types";

function formatParams(value: number | null, isEstimated?: boolean): string {
  if (value === null) return "— params";
  const label = value >= 1 ? `${value}B` : `${Math.round(value * 1000)}M`;
  return isEstimated ? `~${label} params (est.)` : `${label} params`;
}

function formatDownloads(value: number | null): string | null {
  if (!value) return null;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M downloads`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}K downloads`;
  return `${value} downloads`;
}

function CardShell({ children, href }: { children: React.ReactNode; href?: string }) {
  const classes =
    "flex min-w-0 flex-col gap-3 rounded-lg border border-border bg-card p-4 transition-colors hover:border-foreground/15";
  if (href) {
    return (
      <Link href={href} className={classes}>
        {children}
      </Link>
    );
  }
  return <div className={classes}>{children}</div>;
}

function CardHeader({ name, subtitle }: { name: string; subtitle: string | null }) {
  return (
    <div className="flex min-w-0 items-center gap-2">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-accent">
        <Boxes className="h-4 w-4 text-accent-foreground" />
      </div>
      <div className="flex min-w-0 flex-col">
        <span className="truncate text-sm font-medium" title={name}>
          {name}
        </span>
        {subtitle ? <span className="truncate text-xs text-muted-foreground">{subtitle}</span> : null}
      </div>
    </div>
  );
}

/** A model already registered in the user's ModelBench workspace. */
export function RegisteredModelCard({ model }: { model: RegisteredModel }) {
  return (
    <CardShell href={`/models/${model.id}`}>
      <div className="flex items-start justify-between gap-2">
        <CardHeader name={model.name} subtitle={model.architecture ?? model.family} />
        <Badge variant={model.source === "huggingface" ? "secondary" : "outline"}>
          {model.source === "huggingface" ? "Hugging Face" : "Manual"}
        </Badge>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <span>{formatParams(model.parameters_billion)}</span>
        <span>·</span>
        <span>{model.license ?? "unknown license"}</span>
        {model.task ? (
          <>
            <span>·</span>
            <span>{model.task}</span>
          </>
        ) : null}
      </div>
    </CardShell>
  );
}

/** A model discovered via Hugging Face search, not yet registered. */
export function DiscoveredModelCard({
  model,
  isRegistered,
  onRegister,
  isRegistering,
}: {
  model: HFModelSummary;
  isRegistered: boolean;
  onRegister: () => void;
  isRegistering: boolean;
}) {
  const downloads = formatDownloads(model.downloads);

  return (
    <div className="flex min-w-0 flex-col gap-3 rounded-lg border border-border bg-card p-4 transition-colors hover:border-foreground/15">
      <div className="flex items-start justify-between gap-2">
        <Link href={`/models/huggingface/${model.hf_model_id}`} className="min-w-0 flex-1">
          <CardHeader name={model.name} subtitle={model.author} />
        </Link>
        {model.is_gated || model.is_private ? (
          <Badge variant="outline">
            <Lock className="h-3 w-3" />
            Gated
          </Badge>
        ) : null}
      </div>

      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <span>{formatParams(model.parameters_billion, model.parameters_estimated)}</span>
        <span>·</span>
        <span>{model.architecture ?? "unknown arch"}</span>
        <span>·</span>
        <span>{model.license ?? "unknown license"}</span>
      </div>
      {model.task || downloads ? (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
          {model.task ? <Badge variant="outline">{model.task}</Badge> : null}
          {downloads ? (
            <span className="flex items-center gap-1">
              <Download className="h-3 w-3" />
              {downloads}
            </span>
          ) : null}
        </div>
      ) : null}

      <Button
        size="sm"
        variant={isRegistered ? "secondary" : "default"}
        disabled={isRegistered || isRegistering}
        onClick={onRegister}
      >
        <Plus className="h-3.5 w-3.5" />
        {isRegistered ? "Registered" : isRegistering ? "Registering…" : "Register"}
      </Button>
    </div>
  );
}
