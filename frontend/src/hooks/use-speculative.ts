import { useEffect, useState } from "react";
import { errorMessage, useApi } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type { RegisteredModel } from "@/lib/huggingface-types";
import type { InferenceEngine } from "@/lib/inference-types";
import {
  toSpeculativeConfig,
  type SpeculativeCapability,
  type SpeculativeCheck,
  type SpeculativeDetection,
  type SpeculativeSettings,
} from "@/lib/speculative-types";

const TYPING_PAUSE_MS = 400;

function useSettled(value: string | undefined): string | undefined {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), TYPING_PAUSE_MS);
    return () => clearTimeout(timer);
  }, [value]);
  return settled;
}

/**
 * Everything the form needs to know about speculative decoding on the chosen
 * engine. Requests nothing while it is switched off.
 */
export function useSpeculative(
  settings: SpeculativeSettings,
  model: RegisteredModel | undefined,
  engine: InferenceEngine | undefined,
  gpuDeviceId: string
) {
  const [detected, setDetected] = useState<SpeculativeDetection | null>(null);
  const [detectionError, setDetectionError] = useState<{
    engineId: string;
    message: string;
  } | null>(null);
  const [isDetecting, setIsDetecting] = useState(false);

  const detection = detected?.engine_id === engine?.id ? detected : null;
  const currentDetectionError =
    detectionError?.engineId === engine?.id ? (detectionError?.message ?? null) : null;
  const version = detection?.engine_version ?? engine?.version ?? null;
  const query = new URLSearchParams({
    engine_type: engine?.engine_type ?? "",
    ...(version && { engine_version: version }),
    ...(model?.architecture && { architecture: model.architecture }),
  });
  const { data: capability, error: capabilityError } = useApi<SpeculativeCapability>(
    settings.isEnabled && engine
      ? `/api/v1/speculative-decoding/capabilities?${query}`
      : null
  );

  const config = toSpeculativeConfig(settings, capability);
  const body =
    config && model && engine
      ? JSON.stringify({
          model_id: model.id,
          inference_engine_id: engine.id,
          gpu_device_id: gpuDeviceId || null,
          speculative_decoding: config,
        })
      : undefined;
  const settledBody = useSettled(body);
  const isCurrent = body !== undefined && body === settledBody;
  const { data: check, error: checkError } = useApi<SpeculativeCheck>(
    // The fragment is not sent. It repeats the check once the version is known.
    isCurrent && capability ? `/api/v1/speculative-decoding/validate#${version}` : null,
    settledBody
  );

  async function detect() {
    if (!engine) return;
    setIsDetecting(true);
    setDetectionError(null);
    try {
      setDetected(
        await apiFetch<SpeculativeDetection>(
          `/api/v1/speculative-decoding/engines/${engine.id}/detect`,
          { method: "POST" }
        )
      );
    } catch (caught) {
      setDetectionError({
        engineId: engine.id,
        message: errorMessage(caught, "The server could not be checked"),
      });
    } finally {
      setIsDetecting(false);
    }
  }

  return {
    config,
    capability,
    check,
    detection,
    error: capabilityError ?? checkError ?? currentDetectionError,
    isDetecting,
    detect,
    hasTarget: model !== undefined && engine !== undefined,
    /** A standard run is always ready; a speculative one only once it passed. */
    isReady: !settings.isEnabled || check?.is_valid === true,
  };
}

export type Speculative = ReturnType<typeof useSpeculative>;
