import { useCallback, useSyncExternalStore } from "react";

const PARAMETER = "run";
const CHANGED = "modelbench:run-changed";

function subscribe(notify: () => void): () => void {
  window.addEventListener(CHANGED, notify);
  window.addEventListener("popstate", notify);
  return () => {
    window.removeEventListener(CHANGED, notify);
    window.removeEventListener("popstate", notify);
  };
}

function read(): string | null {
  const id = new URLSearchParams(window.location.search).get(PARAMETER);
  // It becomes part of an API path, so anything but an id is ignored.
  return id && /^[\w-]+$/.test(id) ? id : null;
}

/**
 * The run that a page shows. It is kept in the address, so a run that is still
 * going can be watched and cancelled after a reload, and its page can be shared.
 */
export function useRunId(): [string | null, (id: string | null) => void] {
  const runId = useSyncExternalStore(subscribe, read, () => null);
  const setRunId = useCallback((id: string | null) => {
    const url = new URL(window.location.href);
    if (id) url.searchParams.set(PARAMETER, id);
    else url.searchParams.delete(PARAMETER);
    window.history.replaceState(window.history.state, "", url);
    window.dispatchEvent(new Event(CHANGED));
  }, []);
  return [runId, setRunId];
}
