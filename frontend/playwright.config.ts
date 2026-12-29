import { defineConfig, devices } from "@playwright/test";

/**
 * Runs against a site that is already up: the local Docker stack, or the
 * deployed one. See docs/deployment.md.
 */
export default defineConfig({
  testDir: "./e2e",
  // One shared sign-in limit and one worker: parallel tests would disturb each other.
  workers: 1,
  timeout: 180_000,
  expect: { timeout: 20_000 },
  reporter: "list",
  use: {
    baseURL: process.env.E2E_BASE_URL ?? "http://localhost:3000",
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
  },
});
