import { useEffect, useState } from "react";
import { apiFetch, ApiError } from "@/lib/api-client";

export function errorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

/**
 * Loads one API resource and reloads it when `path` changes. A null path loads
 * nothing. Responses to a superseded path are dropped.
 */
export function useApi<T>(path: string | null): { data: T | null; error: string | null } {
  const [state, setState] = useState<{
    path: string;
    data: T | null;
    error: string | null;
  }>();

  useEffect(() => {
    if (!path) return;
    let isStale = false;
    apiFetch<T>(path)
      .then((data) => {
        if (!isStale) setState({ path, data, error: null });
      })
      .catch((error: unknown) => {
        if (!isStale)
          setState({ path, data: null, error: errorMessage(error, "Failed to load") });
      });
    return () => {
      isStale = true;
    };
  }, [path]);

  return state && state.path === path ? state : { data: null, error: null };
}
