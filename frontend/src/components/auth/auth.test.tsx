import { render, screen, waitFor } from "@testing-library/react";
import { fireEvent } from "@testing-library/dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getToken, setToken } from "@/lib/session";
import { AuthGate, useCurrentUser } from "./auth-gate";
import { LoginForm } from "./login-form";

const router = vi.hoisted(() => ({ replace: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => router }));

const USER = { id: "1", email: "a@example.com", full_name: null, role: "member" };

function respond(status: number, data: unknown, error: string | null = null) {
  vi.stubGlobal("fetch", async () =>
    Response.json({ success: status < 400, data, error }, { status })
  );
}

function Dashboard() {
  return <p>Hello {useCurrentUser().email}</p>;
}

beforeEach(() => router.replace.mockClear());
afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
  window.history.replaceState(null, "", "/");
});

describe("AuthGate", () => {
  it("sends a visitor to sign in and back to the page they wanted", async () => {
    window.history.replaceState(null, "", "/models?tab=all");
    render(
      <AuthGate>
        <Dashboard />
      </AuthGate>
    );

    await waitFor(() =>
      expect(router.replace).toHaveBeenCalledWith("/login?next=%2Fmodels%3Ftab%3Dall")
    );
    expect(screen.queryByText(/Hello/)).not.toBeInTheDocument();
  });

  it("shows the dashboard once the API confirms the session", async () => {
    setToken("abc");
    respond(200, USER);
    render(
      <AuthGate>
        <Dashboard />
      </AuthGate>
    );

    expect(await screen.findByText("Hello a@example.com")).toBeInTheDocument();
  });

  it("asks to sign in again when the session was refused", async () => {
    setToken("expired");
    respond(401, null, "Sign in again");
    render(
      <AuthGate>
        <Dashboard />
      </AuthGate>
    );

    await waitFor(() => expect(router.replace).toHaveBeenCalled());
  });

  it("keeps the session while the API is down", async () => {
    setToken("abc");
    respond(503, null, "Unavailable");
    render(
      <AuthGate>
        <Dashboard />
      </AuthGate>
    );

    expect(await screen.findByRole("alert")).toHaveTextContent("Unavailable");
    expect(getToken()).toBe("abc");
    expect(router.replace).not.toHaveBeenCalled();
  });
});

describe("LoginForm", () => {
  function submit() {
    render(<LoginForm />);
    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "a@example.com" },
    });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "secret" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
  }

  it("stores the token and opens the requested page", async () => {
    window.history.replaceState(null, "", "/login?next=%2Freports");
    respond(200, { access_token: "new", user: USER });
    submit();

    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/reports"));
    expect(getToken()).toBe("new");
  });

  it("shows why sign-in failed", async () => {
    respond(401, null, "Wrong email or password");
    submit();

    expect(await screen.findByRole("alert")).toHaveTextContent("Wrong email or password");
    expect(getToken()).toBeNull();
  });
});
