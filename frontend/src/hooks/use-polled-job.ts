import { useEffect, useState } from "react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import { TERMINAL_STATUSES, type BenchmarkJobStatus } from "@/lib/benchmark-types";

const POLL_INTERVAL_MS = 1500;
const RETRY_INTERVAL_MS = 5000;

/**
 * Follows a run until it ends. After a failed request it keeps the last known
 * state, reports the problem and tries again.
 */
export function usePolledJob<T extends { status: BenchmarkJobStatus }>(
  path: string | null
): { job: T | null; error: string | null } {
  const [state, setState] = useState<{
    path: string;
    job: T | null;
    error: string | null;
  }>();

  useEffect(() => {
    if (!path) return;
    let isStopped = false;
    let timer: ReturnType<typeof setTimeout>;

    async function poll() {
      try {
        const job = await apiFetch<T>(path!);
        if (isStopped) return;
        setState({ path: path!, job, error: null });
        if (!TERMINAL_STATUSES.includes(job.status))
          timer = setTimeout(poll, POLL_INTERVAL_MS);
      } catch (error) {
        if (isStopped) return;
        const message = errorMessage(error, "The status could not be loaded");
        setState((last) => ({
          path: path!,
          job: last?.path === path ? last.job : null,
          error: message,
        }));
        timer = setTimeout(poll, RETRY_INTERVAL_MS);
      }
    }

    void poll();
    return () => {
      isStopped = true;
      clearTimeout(timer);
    };
  }, [path]);

  return state && state.path === path ? state : { job: null, error: null };
}
