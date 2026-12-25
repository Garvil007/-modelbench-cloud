import { notFound } from "next/navigation";
import { Construction } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { NAV_ITEMS } from "@/lib/nav-config";

const KNOWN_MODULES = new Set(
  NAV_ITEMS.filter((item) => item.href !== "/").map((item) =>
    item.href.replace("/", "")
  )
);

export function generateStaticParams() {
  return Array.from(KNOWN_MODULES).map((module) => ({ module }));
}

export default async function ModulePage({
  params,
}: {
  params: Promise<{ module: string }>;
}) {
  const { module } = await params;

  if (!KNOWN_MODULES.has(module)) {
    notFound();
  }

  const navItem = NAV_ITEMS.find((item) => item.href === `/${module}`);
  const title = navItem?.title ?? module;

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title={title}
        description="This module is scheduled for a later milestone."
      />
      <div className="px-6">
        <EmptyState
          icon={Construction}
          title="Not implemented yet"
          description={`The ${title} module is part of the roadmap and has not been built in this milestone.`}
        />
      </div>
    </div>
  );
}
