import { Suspense } from "react";
import { SidebarProvider, SidebarInset } from "@/components/ui/sidebar";
import { AppSidebar } from "@/components/layout/app-sidebar";
import { Header } from "@/components/layout/header";
import { SystemBanner } from "@/components/layout/system-status";
import { AuthGate } from "@/components/auth/auth-gate";

export default function DashboardLayout({ children }: { children: React.ReactNode }) {
  return (
    <AuthGate>
      <SidebarProvider>
        <Suspense fallback={null}>
          <AppSidebar />
        </Suspense>
        <SidebarInset className="min-w-0">
          <Suspense fallback={<div className="h-14 shrink-0 border-b border-border" />}>
            <Header />
          </Suspense>
          <SystemBanner />
          <main className="flex flex-1 flex-col pb-10">{children}</main>
        </SidebarInset>
      </SidebarProvider>
    </AuthGate>
  );
}
