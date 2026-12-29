import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiFetch } from "./api-client";
import { getToken, safeNextPath, setToken } from "./session";

function respond(status: number, body: unknown) {
  const fetchMock = vi.fn<typeof fetch>(async () => Response.json(body, { status }));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("safeNextPath", () => {
  it("keeps a page of this site with its query", () => {
    expect(safeNextPath("?next=%2Fmodels%3Ftab%3Dall")).toBe("/models?tab=all");
    expect(safeNextPath("")).toBe("/");
  });

  it.each([
    "https://evil.example",
    "//evil.example",
    "/\\evil.example",
    "javascript:alert(1)",
    "/.//evil.example",
  ])("does not leave the site for %s", (next) => {
    const path = safeNextPath(`?next=${encodeURIComponent(next)}`);
    expect(new URL(path, window.location.origin).origin).toBe(window.location.origin);
  });
});

describe("apiFetch", () => {
  it("sends the token and unwraps the data", async () => {
    setToken("abc");
    const fetchMock = respond(200, { success: true, data: [1], error: null });

    await expect(apiFetch("/api/v1/models")).resolves.toEqual([1]);

    expect(fetchMock.mock.calls[0][1]?.headers).toMatchObject({
      Authorization: "Bearer abc",
    });
  });

  it("ends the session when the API no longer accepts it", async () => {
    setToken("expired");
    respond(401, { success: false, data: null, error: "Sign in again" });

    await expect(apiFetch("/api/v1/models")).rejects.toThrow("Sign in again");

    expect(getToken()).toBeNull();
  });

  it("keeps a newer session when an old request is refused", async () => {
    setToken("old");
    vi.stubGlobal("fetch", async () => {
      setToken("new");
      return Response.json({ success: false, error: "expired" }, { status: 401 });
    });

    await expect(apiFetch("/api/v1/models")).rejects.toThrow("expired");

    expect(getToken()).toBe("new");
  });

  it("explains an unreachable API but passes on a cancelled request", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("Failed to fetch");
    });
    await expect(apiFetch("/x")).rejects.toMatchObject({ name: "ApiError", status: 0 });

    vi.stubGlobal("fetch", async () => {
      throw new DOMException("cancelled", "AbortError");
    });
    await expect(apiFetch("/x")).rejects.not.toBeInstanceOf(ApiError);
  });

  it("reports a proxy's HTML error page as a failure", async () => {
    vi.stubGlobal("fetch", async () => new Response("<html>", { status: 502 }));

    await expect(apiFetch("/x")).rejects.toThrow("Request failed: 502");
  });
});
