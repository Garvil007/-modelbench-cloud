import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { usePolledJob } from "./use-polled-job";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("follows a run through a failed request and stops when it ends", async () => {
  const answers = [
    { status: 200, data: { status: "running" }, error: null },
    { status: 503, data: null, error: "Database is down" },
    { status: 200, data: { status: "completed" }, error: null },
  ];
  const fetchMock = vi.fn(async () => {
    const { status, data, error } = answers.shift()!;
    return Response.json({ success: status < 400, data, error }, { status });
  });
  vi.stubGlobal("fetch", fetchMock);
  const { result } = renderHook(() => usePolledJob("/job"));

  await act(() => vi.advanceTimersByTimeAsync(0));
  expect(result.current).toMatchObject({ job: { status: "running" }, error: null });

  await act(() => vi.advanceTimersByTimeAsync(1500));
  expect(result.current).toMatchObject({
    job: { status: "running" },
    error: "Database is down",
  });

  await act(() => vi.advanceTimersByTimeAsync(5000));
  expect(result.current).toMatchObject({ job: { status: "completed" }, error: null });

  await act(() => vi.advanceTimersByTimeAsync(60_000));
  expect(fetchMock).toHaveBeenCalledTimes(3);
});
