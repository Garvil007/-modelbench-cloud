import { describe, expect, it } from "vitest";
import { env } from "./env";

describe("env", () => {
  it("falls back to local defaults when not set", () => {
    expect(env.apiUrl).toBe("http://localhost:8000");
    expect(env.wsUrl).toBe("ws://localhost:8000");
  });
});
