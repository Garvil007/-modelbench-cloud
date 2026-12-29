"use client";

import {
  createContext,
  useContext,
  useEffect,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { useRouter } from "next/navigation";
import { TriangleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useApi } from "@/hooks/use-api";
import type { CurrentUser } from "@/lib/auth-types";
import { getToken, subscribeToToken } from "@/lib/session";

const UserContext = createContext<CurrentUser | null>(null);

export function useCurrentUser(): CurrentUser {
  const user = useContext(UserContext);
  if (!user) throw new Error("useCurrentUser must be used inside AuthGate");
  return user;
}

/**
 * Shows the dashboard to signed-in users and sends everyone else to /login.
 * This is navigation, not protection: the API checks every request itself.
 */
export function AuthGate({ children }: { children: ReactNode }) {
  const router = useRouter();
  // Undefined while the server renders, which has no access to the token.
  const token = useSyncExternalStore(subscribeToToken, getToken, () => undefined);
  const { data: user, error } = useApi<CurrentUser>(token ? "/api/v1/auth/me" : null);

  useEffect(() => {
    if (token !== null) return;
    const { pathname, search } = window.location;
    router.replace(`/login?next=${encodeURIComponent(pathname + search)}`);
  }, [token, router]);

  if (token && user) return <UserContext value={user}>{children}</UserContext>;
  if (token && error) return <ConnectionProblem message={error} />;
  return <DashboardSkeleton />;
}

function ConnectionProblem({ message }: { message: string }) {
  return (
    <main
      role="alert"
      className="flex flex-1 flex-col items-center justify-center gap-4 p-6 text-center"
    >
      <TriangleAlert className="h-8 w-8 text-muted-foreground" />
      <div className="flex flex-col gap-1">
        <h1 className="text-lg font-semibold">ModelBench is not available right now</h1>
        <p className="text-sm text-muted-foreground">{message}</p>
      </div>
      <Button onClick={() => window.location.reload()}>Try again</Button>
    </main>
  );
}

function DashboardSkeleton() {
  return (
    <div role="status" aria-label="Loading" className="flex min-h-svh flex-1">
      <div className="hidden w-64 flex-col gap-3 border-r border-border p-4 md:flex">
        <Skeleton className="h-6 w-32" />
        {Array.from({ length: 8 }).map((_, i) => (
          <Skeleton key={i} className="h-7 w-full" />
        ))}
      </div>
      <div className="flex flex-1 flex-col gap-6 p-6">
        <Skeleton className="h-8 w-56" />
        <Skeleton className="h-64 w-full" />
      </div>
    </div>
  );
}
