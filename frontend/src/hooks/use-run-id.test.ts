import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { useRunId } from "./use-run-id";

const RUN = "0b9f7b3e-6a51-4c57-9a43-1f3f0f6f2a11";

afterEach(() => window.history.replaceState(null, "", "/"));

it("finds the run again after a reload", () => {
  const first = renderHook(() => useRunId());
  act(() => first.result.current[1](RUN));
  first.unmount();

  const reloaded = renderHook(() => useRunId());

  expect(window.location.search).toBe(`?run=${RUN}`);
  expect(reloaded.result.current[0]).toBe(RUN);
});

it("keeps the rest of the address", () => {
  window.history.replaceState(null, "", "/x?tab=1");
  const { result } = renderHook(() => useRunId());
  act(() => result.current[1](RUN));
  act(() => result.current[1](null));

  expect(window.location.href).toMatch(/\/x\?tab=1$/);
  expect(result.current[0]).toBeNull();
});

it("ignores an address that names another API path", () => {
  window.history.replaceState(null, "", "/x?run=../models/1");
  expect(renderHook(() => useRunId()).result.current[0]).toBeNull();
});
