import { expect, test } from "@playwright/test";
import { openSignedIn } from "./helpers";

// Creates a model and a job, so it is not part of the @smoke tests.
test("a benchmark runs on a worker and shows measured results", async ({ page }) => {
  await openSignedIn(page, "/");
  const token = await page.evaluate(() => localStorage.getItem("modelbench.token"));
  const apiUrl = process.env.E2E_API_URL ?? "http://localhost:8000";
  const name = `e2e-${Date.now()}`;
  const created = await page.request.post(`${apiUrl}/api/v1/models`, {
    headers: { Authorization: `Bearer ${token}` },
    data: { name, provider: "e2e" },
  });
  expect(created.status()).toBe(201);

  await page.goto("/benchmarks");
  await page.getByLabel("Model", { exact: true }).selectOption({ label: name });
  const engine = page.getByLabel("Inference engine");
  await engine.selectOption({ label: "tiny-gpt2-cpu (transformers)" });
  await page.getByRole("button", { name: "Start benchmark" }).click();

  const progress = page.getByRole("region", { name: "Live progress" });
  await expect(progress).toBeVisible();
  // The first run downloads the model.
  await expect(progress.getByText("Completed", { exact: true })).toBeVisible({
    timeout: 150_000,
  });
  await expect(page.getByText("Results", { exact: true })).toBeVisible();
});
