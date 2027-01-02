import { StatusBadge } from "@/components/data-display/status-badge";
import {
  SPECULATIVE_METHOD_LABELS,
  type SpeculativeDecoding,
  type VerifiedSpeculation,
} from "@/lib/speculative-types";

const SETTING_LABELS: Record<string, string> = {
  method: "method",
  target_model: "target model",
  target_revision: "target revision",
  draft_model: "draft model",
  draft_revision: "draft revision",
  num_speculative_tokens: "speculative tokens",
  num_steps: "draft steps",
  eagle_topk: "branches per step",
  num_speculative_tokens_per_batch_size: "a token count that changes with the load",
  rejection_sample_method: "lossy acceptance (answers can change)",
};

/** With its value, unless the name says it all. */
function reportedSetting(proof: VerifiedSpeculation, name: string) {
  const isRevision = name === "target_revision" || name === "draft_revision";
  const value = isRevision ? proof[name] : proof.engine_options[name];
  return [SETTING_LABELS[name] ?? name, value].filter((part) => part != null).join(" ");
}

const names = (settings: string[]) =>
  settings.map((name) => SETTING_LABELS[name] ?? name).join(", ");

/** What the run was supposed to use, and how much of that the server confirmed. */
export function SpeculativeSummary({
  settings,
  metadata,
}: {
  settings: SpeculativeDecoding;
  metadata: Record<string, unknown> | null;
}) {
  const proof = metadata?.speculative_decoding as VerifiedSpeculation | undefined;
  const undeclared = proof?.undeclared ?? [];
  const isComplete = proof?.unconfirmed.length === 0;
  return (
    <section
      aria-label="Speculative decoding"
      className="flex flex-col items-start gap-1.5 rounded-lg border p-3 text-sm"
    >
      <StatusBadge status={isComplete ? "success" : "warning"}>
        {proof
          ? isComplete
            ? "Confirmed by the server"
            : "Partly confirmed by the server"
          : "Not confirmed by the worker"}
      </StatusBadge>
      <p>
        Speculative decoding:{" "}
        {settings.method && SPECULATIVE_METHOD_LABELS[settings.method]}, draft model{" "}
        {settings.draft_model}, {settings.num_speculative_tokens} tokens per step
      </p>
      {proof && undeclared.length > 0 && (
        <p>
          The server also uses{" "}
          {undeclared.map((name) => reportedSetting(proof, name)).join(", ")}, which you
          did not state.
        </p>
      )}
      {proof ? (
        <p className="text-xs text-muted-foreground">
          Confirmed: {names(proof.verified)}.
          {!isComplete && ` Only stated by you: ${names(proof.unconfirmed)}.`} The
          acceptance rate is not collected yet.
        </p>
      ) : (
        <p className="text-xs text-muted-foreground">
          The worker saved no proof that the server used it. An outdated worker ignores
          this setting, so these numbers may be those of a standard run.
        </p>
      )}
    </section>
  );
}
