import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EnginePanel } from "./engine-panel";

const ENGINE = {
  id: "1",
  name: "demo-engine",
  engine_type: "vllm",
  model_path: null,
  device: "auto",
  is_demo: true,
  unavailable_reason: null,
};

function stubApi() {
  const calls: { method?: string; body?: unknown }[] = [];
  vi.stubGlobal("fetch", async (_url: string, init?: RequestInit) => {
    calls.push({
      method: init?.method,
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    });
    return Response.json({ success: true, data: [ENGINE], error: null });
  });
  return calls;
}

afterEach(() => vi.unstubAllGlobals());

describe("EnginePanel", () => {
  it("lets a member look but not change anything", async () => {
    stubApi();
    render(<EnginePanel canEdit={false} />);

    expect(await screen.findByText("demo-engine")).toBeInTheDocument();
    expect(screen.getByText("Demo data")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("asks before it disables an engine", async () => {
    const calls = stubApi();
    render(<EnginePanel canEdit />);

    fireEvent.click(await screen.findByRole("button", { name: "Disable demo-engine" }));
    expect(calls).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Disable now" }));

    await waitFor(() => expect(calls.map((call) => call.method)).toContain("DELETE"));
  });

  it("saves a local engine without fields that belong to a server", async () => {
    const calls = stubApi();
    render(<EnginePanel canEdit />);
    fireEvent.click(await screen.findByRole("button", { name: "Add engine" }));
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "cpu" } });
    fireEvent.change(screen.getByLabelText("Hugging Face model"), {
      target: { value: "owner/model" },
    });
    fireEvent.submit(screen.getByRole("form", { name: "Add engine" }));

    await waitFor(() => expect(calls).toHaveLength(3));
    expect(calls[1].body).toEqual({
      name: "cpu",
      engine_type: "transformers",
      model_path: "owner/model",
      endpoint_url: null,
      api_key: null,
      device: "cpu",
      is_demo: false,
    });
  });
});
