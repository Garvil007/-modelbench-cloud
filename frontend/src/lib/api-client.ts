import { env } from "@/lib/env";
import { clearToken, getToken } from "@/lib/session";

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
 * Sends a request as the signed-in user. Every failure becomes an ApiError
 * with a message fit to show; status 0 means no response arrived.
 */
export async function apiRequest(path: string, init?: RequestInit): Promise<Response> {
  const token = getToken();
  let response: Response;
  try {
    response = await fetch(`${env.apiUrl}${path}`, {
      ...init,
      headers: {
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...init?.headers,
      },
    });
  } catch (error) {
    // Callers cancel requests on purpose and expect to see that.
    if (error instanceof DOMException) throw error;
    throw new ApiError(
      "The API could not be reached. Check your connection and try again.",
      0
    );
  }
  if (response.ok) return response;

  // Ends the session, unless another sign-in replaced it in the meantime.
  if (response.status === 401 && token && token === getToken()) clearToken();
  const body = (await response.json().catch(() => null)) as ApiEnvelope<null> | null;
  throw new ApiError(
    body?.error ?? `Request failed: ${response.status}`,
    response.status
  );
}

/** Sends a request and unwraps the API's {success, data, error} envelope. */
export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await apiRequest(path, init);
  const body = (await response.json().catch(() => null)) as ApiEnvelope<T> | null;
  if (!body?.success) {
    throw new ApiError(
      body?.error ?? "The API sent an unexpected response",
      response.status
    );
  }
  return body.data as T;
}
