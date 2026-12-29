import { describe, expect, it } from "vitest";
import { resolveApiUrl } from "./env";

describe("resolveApiUrl", () => {
  it("uses the local API only outside production", () => {
    expect(resolveApiUrl(undefined, false)).toBe("http://localhost:8000");
    expect(() => resolveApiUrl(undefined, true)).toThrow("NEXT_PUBLIC_API_URL");
    expect(() => resolveApiUrl("", true)).toThrow("NEXT_PUBLIC_API_URL");
  });

  it("drops a trailing slash, which would double up with request paths", () => {
    expect(resolveApiUrl("https://api.example.com/", true)).toBe(
      "https://api.example.com"
    );
  });

  it("refuses an address the browser cannot call", () => {
    expect(() => resolveApiUrl("api.example.com", true)).toThrow();
    expect(() => resolveApiUrl("ws://api.example.com", true)).toThrow("https://");
  });
});
