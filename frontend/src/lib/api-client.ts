import { env } from "@/lib/env";

export interface ApiEnvelope<T> {
  success: boolean;
  data: T | null;
  error: string | null;
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * Thin fetch wrapper for the FastAPI backend.
 * Unwraps the {success, data, error} envelope and throws ApiError on failure
 * so callers (React Query, etc.) get a single, predictable error path.
 */
export async function apiFetch<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${env.apiUrl}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...init?.headers,
    },
  });

  const body = (await res.json().catch(() => null)) as ApiEnvelope<T> | null;

  if (!res.ok || !body || !body.success) {
    throw new ApiError(body?.error ?? `Request failed: ${res.status}`, res.status);
  }

  return body.data as T;
}
