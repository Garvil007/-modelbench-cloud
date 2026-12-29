const LOCAL_API_URL = "http://localhost:8000";

/**
 * Next.js replaces NEXT_PUBLIC_* at build time. A production build without the
 * API address would send visitors' browsers to their own localhost, so it
 * fails instead.
 */
export function resolveApiUrl(value: string | undefined, isProduction: boolean): string {
  if (!value) {
    if (isProduction)
      throw new Error("NEXT_PUBLIC_API_URL must be set for a production build");
    return LOCAL_API_URL;
  }
  if (!/^https?:$/.test(new URL(value).protocol)) {
    throw new Error("NEXT_PUBLIC_API_URL must start with https:// or http://");
  }
  return value.replace(/\/+$/, "");
}

export const env = {
  apiUrl: resolveApiUrl(
    process.env.NEXT_PUBLIC_API_URL,
    process.env.NODE_ENV === "production"
  ),
} as const;
