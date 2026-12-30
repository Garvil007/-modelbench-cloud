import { expect, test } from "@playwright/test";
import { openSignedIn, signIn } from "./helpers";

// Safe to run against production: these tests only read.
test.describe("@smoke", () => {
  test("a visitor has to sign in and lands on the page they asked for", async ({
    page,
  }) => {
    await page.goto("/models");
    await expect(page).toHaveURL(/\/login\?next=%2Fmodels/);

    await signIn(page, "definitely-wrong");
    // Next.js adds an empty alert of its own.
    await expect(page.getByRole("alert").filter({ hasText: /password/i })).toBeVisible();

    await signIn(page);
    await expect(page).toHaveURL(/\/models$/);
    await expect(page.getByRole("heading", { name: "Model Registry" })).toBeVisible();
  });

  test("the site talks to the API and states honestly whether a GPU is connected", async ({
    page,
  }) => {
    const problems: string[] = [];
    page.on("console", (message) => {
      if (message.type() === "error") problems.push(message.text());
    });
    const healthResponse = page.waitForResponse((r) =>
      r.url().endsWith("/api/v1/health")
    );
    await openSignedIn(page, "/settings");
    const { data: health } = await (await healthResponse).json();

    const row = (name: string) =>
      page.locator("dl > div").filter({ has: page.getByText(name, { exact: true }) });
    await expect(row("Database")).toContainText("Connected");
    await expect(row("Job queue")).toContainText("Connected");
    await expect(row("GPU worker")).toContainText(
      health.gpu_worker ? "Connected" : "Not connected"
    );

    await page.getByRole("link", { name: "GPU Monitor" }).click();
    await expect(page.getByRole("heading", { name: "GPU Monitor" })).toBeVisible();
    if (!health.gpu_worker) {
      await expect(page.getByText("No NVIDIA GPU detected")).toBeVisible();
    }
    expect(problems).toEqual([]);
  });

  test("every page loads without an error", async ({ page }) => {
    await openSignedIn(page, "/");
    const failures: string[] = [];
    page.on("pageerror", (error) => failures.push(error.message));
    page.on("response", (response) => {
      if (response.status() >= 400)
        failures.push(`${response.status()} ${response.url()}`);
    });

    for (const link of await page.locator("[data-sidebar=menu-button]").all()) {
      await link.click();
      await page.waitForLoadState("networkidle");
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    }

    expect(failures).toEqual([]);
  });

  test("no page scrolls sideways on a narrow phone", async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 800 });
    await openSignedIn(page, "/");
    for (const path of ["/", "/models", "/benchmarks", "/performance", "/reports", "/settings"]) {
      await page.goto(path);
      await page.waitForLoadState("networkidle");
      const overflow = await page.evaluate(() => {
        const root = document.documentElement;
        return root.scrollWidth - root.clientWidth;
      });
      expect(overflow, path).toBe(0);
    }
  });

  test("signing out ends access", async ({ page }) => {
    await openSignedIn(page, "/");
    await page.getByRole("button", { name: "User menu" }).click();
    await page.getByRole("menuitem", { name: "Sign out" }).click();
    await expect(page).toHaveURL(/\/login/);

    await page.goto("/settings");
    await expect(page).toHaveURL(/\/login/);
  });
});
