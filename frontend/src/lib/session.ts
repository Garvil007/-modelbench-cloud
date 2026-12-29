/**
 * The signed-in session: the API's bearer token, kept in localStorage.
 *
 * The API runs on another domain than this site, where browsers increasingly
 * block its cookies. The cost is that a script injected into this page could
 * read the token; docs/deployment.md covers the tradeoff.
 */
const TOKEN_KEY = "modelbench.token";
const listeners = new Set<() => void>();

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string): void {
  localStorage.setItem(TOKEN_KEY, token);
  listeners.forEach((notify) => notify());
}

export function clearToken(): void {
  localStorage.removeItem(TOKEN_KEY);
  listeners.forEach((notify) => notify());
}

export function subscribeToToken(notify: () => void): () => void {
  listeners.add(notify);
  // Fires when another tab signs in or out.
  window.addEventListener("storage", notify);
  return () => {
    listeners.delete(notify);
    window.removeEventListener("storage", notify);
  };
}

/** The page to open after signing in. Anything outside this site becomes "/". */
export function safeNextPath(search: string): string {
  const next = new URLSearchParams(search).get("next") ?? "/";
  const url = URL.parse(next, window.location.origin);
  if (!url || url.origin !== window.location.origin) return "/";
  return `${url.pathname}${url.search}`.replace(/^\/{2,}/, "/");
}
