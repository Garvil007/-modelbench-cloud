"use client";

import { useEffect, useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { Gauge } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type { LoginResult } from "@/lib/auth-types";
import { getToken, safeNextPath, setToken } from "@/lib/session";

export function LoginForm() {
  const router = useRouter();
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (getToken()) router.replace(safeNextPath(window.location.search));
  }, [router]);

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setIsSubmitting(true);
    setError(null);
    try {
      const { access_token } = await apiFetch<LoginResult>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({
          email: form.get("email"),
          password: form.get("password"),
        }),
      });
      setToken(access_token);
      router.replace(safeNextPath(window.location.search));
    } catch (caught) {
      setError(errorMessage(caught, "Sign-in failed. Try again."));
      setIsSubmitting(false);
    }
  }

  return (
    <Card className="w-full max-w-sm">
      <CardHeader>
        <div className="mb-2 flex h-8 w-8 items-center justify-center rounded-md bg-primary">
          <Gauge className="h-4 w-4 text-primary-foreground" />
        </div>
        <CardTitle>
          <h1>Sign in to ModelBench</h1>
        </CardTitle>
        <CardDescription>Accounts are created by an administrator.</CardDescription>
      </CardHeader>
      <CardContent>
        {/* POST keeps the password out of the URL if JavaScript has not loaded. */}
        <form method="post" onSubmit={signIn} className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="email">Email</Label>
            <Input
              id="email"
              name="email"
              type="email"
              autoComplete="username"
              required
            />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="password">Password</Label>
            <Input
              id="password"
              name="password"
              type="password"
              autoComplete="current-password"
              required
            />
          </div>
          {error && (
            <p
              role="alert"
              className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive"
            >
              {error}
            </p>
          )}
          <Button type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Signing in…" : "Sign in"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
