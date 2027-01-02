import { useEffect, useState } from "react";
import { apiFetch, ApiError } from "@/lib/api-client";

export function errorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

/**
 * Loads one API resource and reloads it when `path` changes. A null path loads
 * nothing. Responses to a superseded path are dropped. With a `body` (serialized
 * JSON), sends a POST.
 */
export function useApi<T>(
  path: string | null,
  body?: string
): { data: T | null; error: string | null } {
  const [state, setState] = useState<{
    path: string;
    body?: string;
    data: T | null;
    error: string | null;
  }>();

  useEffect(() => {
    if (!path) return;
    let isStale = false;
    apiFetch<T>(path, body === undefined ? undefined : { method: "POST", body })
      .then((data) => {
        if (!isStale) setState({ path, body, data, error: null });
      })
      .catch((error: unknown) => {
        if (!isStale)
          setState({
            path,
            body,
            data: null,
            error: errorMessage(error, "Failed to load"),
          });
      });
    return () => {
      isStale = true;
    };
  }, [path, body]);

  return state && state.path === path && state.body === body
    ? state
    : { data: null, error: null };
}

/**
 * Like `useApi`, but keeps the previous data while a changed request loads, so
 * charts do not blink. With a `body` (serialized JSON), sends a POST.
 */
export function useHeldApi<T>(
  path: string,
  body?: string
): { data: T | null; error: string | null; isLoading: boolean } {
  const [state, setState] = useState<{
    path: string;
    body?: string;
    data: T | null;
    error: string | null;
  }>();

  useEffect(() => {
    let isStale = false;
    apiFetch<T>(path, body === undefined ? undefined : { method: "POST", body })
      .then((data) => {
        if (!isStale) setState({ path, body, data, error: null });
      })
      .catch((error: unknown) => {
        if (!isStale)
          setState({
            path,
            body,
            data: null,
            error: errorMessage(error, "Failed to load"),
          });
      });
    return () => {
      isStale = true;
    };
  }, [path, body]);

  return {
    data: state?.data ?? null,
    error: state?.error ?? null,
    isLoading: !state || state.path !== path || state.body !== body,
  };
}
