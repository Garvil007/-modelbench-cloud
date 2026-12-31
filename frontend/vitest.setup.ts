import "@testing-library/jest-dom/vitest";
import { afterEach } from "vitest";

// Pages keep the shown run in the address.
afterEach(() => window.history.replaceState(null, "", "/"));
