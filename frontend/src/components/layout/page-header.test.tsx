import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PageHeader } from "./page-header";

describe("PageHeader", () => {
  it("renders the title", () => {
    render(<PageHeader title="Overview" />);
    expect(screen.getByText("Overview")).toBeInTheDocument();
  });

  it("renders the description when provided", () => {
    render(<PageHeader title="Overview" description="Everything in one place." />);
    expect(screen.getByText("Everything in one place.")).toBeInTheDocument();
  });

  it("omits the description when not provided", () => {
    render(<PageHeader title="Overview" />);
    expect(screen.queryByText("Everything in one place.")).not.toBeInTheDocument();
  });
});
