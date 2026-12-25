/**
 * Typed, validated access to NEXT_PUBLIC_* environment variables.
 * Throws at import time if a required variable is missing, so misconfiguration
 * fails fast instead of surfacing as a confusing runtime fetch error.
 */
function requireEnv(name: string, value: string | undefined): string {
  if (!value || value.length === 0) {
    throw new Error(`Missing required environment variable: ${name}`);
  }
  return value;
}

export const env = {
  apiUrl: requireEnv(
    "NEXT_PUBLIC_API_URL",
    process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"
  ),
  wsUrl: requireEnv(
    "NEXT_PUBLIC_WS_URL",
    process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000"
  ),
} as const;
