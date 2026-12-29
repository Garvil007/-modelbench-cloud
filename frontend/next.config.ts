import type { NextConfig } from "next";
import { resolveApiUrl } from "./src/lib/env";

const isDevelopment = process.env.NODE_ENV === "development";
const apiUrl = resolveApiUrl(process.env.NEXT_PUBLIC_API_URL, !isDevelopment);

if (process.env.VERCEL && !apiUrl.startsWith("https://")) {
  throw new Error(
    "NEXT_PUBLIC_API_URL must use https://. Browsers block http:// calls from Vercel."
  );
}

// Pages are prerendered, so Next.js' inline scripts cannot carry a nonce and
// need 'unsafe-inline'. connect-src still limits where a script can send data.
const contentSecurityPolicy = [
  "default-src 'self'",
  `script-src 'self' 'unsafe-inline'${isDevelopment ? " 'unsafe-eval'" : ""}`,
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' blob: data:",
  "font-src 'self'",
  `connect-src 'self' ${new URL(apiUrl).origin}${isDevelopment ? " ws:" : ""}`,
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join("; ");

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  poweredByHeader: false,
  // Set by infrastructure/docker/Dockerfile.frontend. Vercel does not need it.
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: [
          { key: "Content-Security-Policy", value: contentSecurityPolicy },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          {
            key: "Permissions-Policy",
            value: "camera=(), microphone=(), geolocation=()",
          },
        ],
      },
    ];
  },
};

export default nextConfig;
