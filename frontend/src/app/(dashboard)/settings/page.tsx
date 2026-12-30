"use client";

import { useTheme } from "next-themes";
import { useCurrentUser } from "@/components/auth/auth-gate";
import { SystemStatusCard } from "@/components/layout/system-status";
import { EnginePanel } from "@/components/settings/engine-panel";
import { PageHeader } from "@/components/layout/page-header";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";

export default function SettingsPage() {
  const { resolvedTheme, setTheme } = useTheme();
  const user = useCurrentUser();

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Settings"
        description="Account, system status and inference engines."
      />

      <div className="flex max-w-3xl flex-col gap-4 px-4 pb-6 sm:px-6">
        <Card>
          <CardHeader>
            <CardTitle>Account</CardTitle>
            <CardDescription>
              An administrator changes accounts and passwords on the server.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="flex flex-col gap-2 text-sm">
              <div className="flex justify-between gap-4">
                <dt>Email</dt>
                <dd className="truncate font-medium">{user.email}</dd>
              </div>
              <div className="flex justify-between gap-4">
                <dt>Role</dt>
                <dd className="font-medium">
                  {user.role === "admin" ? "Administrator" : "Member"}
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>

        <SystemStatusCard />

        <EnginePanel canEdit={user.role === "admin"} />

        <Card>
          <CardHeader>
            <CardTitle>Appearance</CardTitle>
            <CardDescription>
              Choose how ModelBench Cloud looks on this device.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="flex gap-2">
              <Button
                variant={resolvedTheme === "light" ? "default" : "outline"}
                size="sm"
                onClick={() => setTheme("light")}
              >
                Light
              </Button>
              <Button
                variant={resolvedTheme === "dark" ? "default" : "outline"}
                size="sm"
                onClick={() => setTheme("dark")}
              >
                Dark
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
