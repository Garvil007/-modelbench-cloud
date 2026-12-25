"use client";

import { useState } from "react";
import { Boxes, Plus } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { SearchBar } from "@/components/data-display/search-bar";
import { Button } from "@/components/ui/button";

export default function ModelsPage() {
  const [search, setSearch] = useState("");

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="Model Registry"
        description="Models available to benchmark."
        action={
          <Button>
            <Plus className="h-4 w-4" />
            Add model
          </Button>
        }
      />

      <div className="flex flex-col gap-4 px-6">
        <SearchBar value={search} onChange={setSearch} placeholder="Search models…" className="max-w-sm" />

        <EmptyState
          icon={Boxes}
          title="No models registered"
          description="Register a Hugging Face model to start comparing latency, throughput, and quality across engines and quantization formats."
        />
      </div>
    </div>
  );
}
