import { Suspense } from "react";
import { SidebarProvider, SidebarInset } from "@/components/ui/sidebar";
import { AppSidebar } from "@/components/layout/app-sidebar";
import { Header } from "@/components/layout/header";

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <SidebarProvider>
      <Suspense fallback={null}>
        <AppSidebar />
      </Suspense>
      <SidebarInset className="min-w-0">
        <Suspense fallback={<div className="h-14 shrink-0 border-b border-border" />}>
          <Header />
        </Suspense>
        <main className="flex flex-1 flex-col pb-10">{children}</main>
      </SidebarInset>
    </SidebarProvider>
  );
}
