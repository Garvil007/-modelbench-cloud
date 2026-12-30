"use client";

import { Suspense, useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { ArrowLeft, ExternalLink, Lock } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiFetch, ApiError } from "@/lib/api-client";
import type { HFModelDetail } from "@/lib/huggingface-types";

function Field({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-sm">{value ?? "—"}</span>
    </div>
  );
}

function Loading() {
  return <div className="px-4 pt-6 sm:px-6 text-sm text-muted-foreground">Loading…</div>;
}

function HuggingFaceModelDetail() {
  const { slug } = useParams<{ slug: string[] }>();
  const router = useRouter();
  const hfModelId = (slug ?? []).join("/");

  const [model, setModel] = useState<HFModelDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [registering, setRegistering] = useState(false);
  const [registered, setRegistered] = useState(false);

  useEffect(() => {
    if (!hfModelId) return;
    let cancelled = false;

    async function load() {
      setLoading(true);
      try {
        const data = await apiFetch<HFModelDetail>(
          `/api/v1/huggingface/models/${hfModelId}`
        );
        if (!cancelled) setModel(data);
      } catch (err) {
        if (!cancelled)
          setError(err instanceof ApiError ? err.message : "Model not found");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
  }, [hfModelId]);

  async function handleRegister() {
    setRegistering(true);
    try {
      await apiFetch("/api/v1/models/from-huggingface", {
        method: "POST",
        body: JSON.stringify({ hf_model_id: hfModelId }),
      });
      setRegistered(true);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to register model");
    } finally {
      setRegistering(false);
    }
  }

  if (loading) {
    return <Loading />;
  }

  if (error || !model) {
    return (
      <div className="flex flex-col gap-4 px-4 pt-6 sm:px-6">
        <p className="text-sm text-destructive">{error ?? "Model not found"}</p>
        <Button variant="outline" size="sm" onClick={() => router.push("/models")}>
          <ArrowLeft className="h-4 w-4" />
          Back to registry
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title={model.name}
        description={`by ${model.author ?? "unknown author"}`}
        action={
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={() => router.push("/models")}>
              <ArrowLeft className="h-4 w-4" />
              Back
            </Button>
            <Button
              size="sm"
              disabled={registering || registered}
              onClick={() => void handleRegister()}
            >
              {registered ? "Registered" : registering ? "Registering…" : "Register"}
            </Button>
          </div>
        }
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="secondary">Hugging Face (not yet registered)</Badge>
          {model.task ? <Badge variant="outline">{model.task}</Badge> : null}
          {model.is_gated || model.is_private ? (
            <Badge variant="outline">
              <Lock className="h-3 w-3" />
              Gated / private
            </Badge>
          ) : null}
          <a
            href={model.model_url}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 text-xs text-primary hover:underline"
          >
            View on Hugging Face
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>

        <div className="grid grid-cols-2 gap-4 rounded-lg border border-border bg-card p-4 sm:grid-cols-3 lg:grid-cols-4">
          <Field label="Author" value={model.author} />
          <Field label="Architecture" value={model.architecture} />
          <Field
            label="Parameters"
            value={
              model.parameters_billion
                ? `${model.parameters_billion}B${model.parameters_estimated ? " (estimate)" : ""}`
                : "Unknown"
            }
          />
          <Field label="License" value={model.license} />
          <Field
            label="Model formats"
            value={
              model.model_formats.length > 0 ? model.model_formats.join(", ") : "Unknown"
            }
          />
          <Field
            label="Quantization available"
            value={
              model.quantization_formats.length > 0
                ? model.quantization_formats.join(", ")
                : "None detected"
            }
          />
          <Field
            label="Estimated memory"
            value={
              model.estimated_memory_gb
                ? `~${model.estimated_memory_gb} GB (estimate)`
                : "Unknown"
            }
          />
          <Field
            label="Downloads"
            value={model.downloads ? model.downloads.toLocaleString() : null}
          />
          <Field label="Likes" value={model.likes} />
          <Field
            label="Last modified"
            value={
              model.last_modified
                ? new Date(model.last_modified).toLocaleDateString()
                : null
            }
          />
        </div>

        <div className="flex flex-col gap-2">
          <span className="text-xs text-muted-foreground">Tags</span>
          <div className="flex flex-wrap gap-1.5">
            {model.tags.map((t) => (
              <Badge key={t} variant="outline">
                {t}
              </Badge>
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-2">
          <span className="text-xs text-muted-foreground">
            Repository files ({model.sibling_files.length})
          </span>
          <div className="max-h-48 overflow-y-auto rounded-lg border border-border bg-card p-3 font-mono text-xs text-muted-foreground">
            {model.sibling_files.map((f) => (
              <div key={f}>{f}</div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

/** The URL is only known per request, so the part that reads it needs a boundary. */
export default function HuggingFaceModelDetailPage() {
  return (
    <Suspense fallback={<Loading />}>
      <HuggingFaceModelDetail />
    </Suspense>
  );
}
