import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NumberField } from "./number-field";

describe("NumberField", () => {
  it.each(["", "0", "11", "1.5"])("refuses %j and says what is allowed", (text) => {
    const onChange = vi.fn();
    render(
      <NumberField label="Requests" initial={5} min={1} max={10} onChange={onChange} />
    );

    fireEvent.change(screen.getByLabelText("Requests"), { target: { value: text } });

    expect(onChange).toHaveBeenLastCalledWith(null);
    expect(screen.getByText("Enter a whole number from 1 to 10.")).toBeInTheDocument();
  });

  it("reports a valid number", () => {
    const onChange = vi.fn();
    render(
      <NumberField label="Requests" initial={5} min={1} max={10} onChange={onChange} />
    );

    fireEvent.change(screen.getByLabelText("Requests"), { target: { value: "10" } });

    expect(onChange).toHaveBeenLastCalledWith(10);
  });
});
