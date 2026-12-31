import { expect, test } from "@playwright/test";
import { openSignedIn } from "./helpers";

// Creates a model and a load test, so it is not part of the @smoke tests.
test("a running load test can still be cancelled after a reload", async ({ page }) => {
  await openSignedIn(page, "/");
  const token = await page.evaluate(() => localStorage.getItem("modelbench.token"));
  const apiUrl = process.env.E2E_API_URL ?? "http://localhost:8000";
  const headers = { Authorization: `Bearer ${token}` };

  const model = await page.request.post(`${apiUrl}/api/v1/models`, {
    headers,
    data: { name: `e2e-reload-${Date.now()}`, provider: "e2e" },
  });
  const engines = await page.request.get(`${apiUrl}/api/v1/engines`, { headers });
  const engine = (await engines.json()).data.find(
    (item: { name: string }) => item.name === "tiny-gpt2-cpu"
  );
  const created = await page.request.post(`${apiUrl}/api/v1/load-tests`, {
    headers,
    data: {
      model_id: (await model.json()).data.id,
      inference_engine_id: engine.id,
      concurrency_levels: [1],
      input_tokens: 64,
      output_tokens: 128,
      num_requests: 10_000,
    },
  });
  expect(created.status()).toBe(201);
  const { id } = (await created.json()).data;

  await page.goto(`/load-testing?run=${id}`);
  const cancel = page.getByRole("button", { name: "Cancel", exact: true });
  await expect(cancel).toBeVisible();
  await page.reload();
  await cancel.click();

  await expect(page.getByRole("button", { name: "Run again" })).toBeVisible();
});
