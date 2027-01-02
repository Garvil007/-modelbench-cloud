export type SpeculativeMethod = "eagle3" | "eagle" | "medusa" | "draft_model";
export type CompatibilityStatus = "supported" | "unverified" | "unsupported";

export const SPECULATIVE_METHOD_LABELS: Record<SpeculativeMethod, string> = {
  eagle3: "EAGLE-3",
  eagle: "EAGLE",
  medusa: "Medusa",
  draft_model: "Draft model",
};

/** The speculative decoding that the engine's server was started with. */
export interface SpeculativeDecodingConfig {
  enabled: boolean;
  method: SpeculativeMethod | null;
  target_model: string | null;
  target_revision: string | null;
  draft_model: string | null;
  draft_revision: string | null;
  num_speculative_tokens: number | null;
  engine_options: Record<string, number>;
  hardware_requirements: { min_gpu_memory_gb: number | null };
}

/** As saved with a run. */
export interface SpeculativeDecoding extends SpeculativeDecodingConfig {
  compatibility: CompatibilityStatus;
  compatibility_notes: string[];
}

export interface SpeculativeCheck {
  is_valid: boolean;
  compatibility: CompatibilityStatus;
  issues: { field: string; message: string }[];
  notes: string[];
  target_model: string | null;
  launch_command: string | null;
}

export interface SpeculativeCapability {
  engine_type: string;
  is_supported: boolean;
  engine_version: string | null;
  checked_versions: string[];
  methods: {
    method: SpeculativeMethod;
    label: string;
    status: CompatibilityStatus;
    detail: string;
  }[];
  options: { name: string; label: string; hint: string; min: number; max: number }[];
  notes: string;
  hardware: string;
  acceptance_metrics: string | null;
}

/** What a running server reported. Null means that it did not say. */
export interface SpeculativeDetection {
  engine_id: string;
  is_active: boolean | null;
  source: string | null;
  engine_version: string | null;
  method: string | null;
  draft_model: string | null;
  num_speculative_tokens: number | null;
  is_synthetic: boolean | null;
  has_acceptance_metrics: boolean;
  detail: string | null;
}

/** What the worker confirmed before it measured anything. */
export interface VerifiedSpeculation {
  engine_version: string | null;
  source: string | null;
  verified: string[];
  unconfirmed: string[];
  /** Reported by the server, but missing in the form. */
  undeclared: string[];
  target_revision: string | null;
  draft_revision: string | null;
  engine_options: Record<string, number>;
}

/** The form's own state. Optional numbers stay text until they are sent. */
export interface SpeculativeSettings {
  isEnabled: boolean;
  method: SpeculativeMethod;
  targetModel: string;
  targetRevision: string;
  draftModel: string;
  draftRevision: string;
  tokens: number | null;
  options: Record<string, string>;
  minGpuMemory: string;
}

export const DEFAULT_SPECULATIVE_TOKENS = 3;
export const MAX_SPECULATIVE_TOKENS = 64;

export const DEFAULT_SPECULATIVE_SETTINGS: SpeculativeSettings = {
  isEnabled: false,
  method: "eagle3",
  targetModel: "",
  targetRevision: "",
  draftModel: "",
  draftRevision: "",
  tokens: DEFAULT_SPECULATIVE_TOKENS,
  options: {},
  minGpuMemory: "",
};

/** Null for a standard run, whose request stays exactly as it always was. */
export function toSpeculativeConfig(
  settings: SpeculativeSettings,
  capability: SpeculativeCapability | null
): SpeculativeDecodingConfig | null {
  if (!settings.isEnabled) return null;
  // Options of an engine that is no longer selected must not be sent.
  const options = (capability?.options ?? [])
    .map(({ name }) => [name, settings.options[name]?.trim() ?? ""] as const)
    .filter(([, text]) => text !== "")
    .map(([name, text]) => [name, Number(text)] as const);
  const memory = settings.minGpuMemory.trim();
  return {
    enabled: true,
    method: settings.method,
    target_model: settings.targetModel.trim() || null,
    target_revision: settings.targetRevision.trim() || null,
    draft_model: settings.draftModel.trim() || null,
    draft_revision: settings.draftRevision.trim() || null,
    num_speculative_tokens: settings.tokens,
    engine_options: Object.fromEntries(options),
    hardware_requirements: { min_gpu_memory_gb: memory ? Number(memory) : null },
  };
}
