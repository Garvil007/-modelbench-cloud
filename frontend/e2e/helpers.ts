import { expect, type Page } from "@playwright/test";

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`Set ${name} to run the end-to-end tests`);
  return value;
}

export async function signIn(
  page: Page,
  password = required("E2E_PASSWORD")
): Promise<void> {
  await page.getByLabel("Email").fill(required("E2E_EMAIL"));
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
}

export async function openSignedIn(page: Page, path: string): Promise<void> {
  await page.goto(path);
  await signIn(page);
  await expect(page.getByRole("button", { name: "User menu" })).toBeVisible();
}
