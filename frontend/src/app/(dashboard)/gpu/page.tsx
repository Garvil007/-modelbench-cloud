import { Cpu } from "lucide-react";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { MetricCard } from "@/components/data-display/metric-card";

export default function GpuMonitorPage() {
  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="GPU Monitor"
        description="Live hardware utilization during benchmark execution."
      />

      <div className="flex flex-col gap-4 px-6">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <MetricCard label="GPU utilization" value="—" icon={Cpu} />
          <MetricCard label="VRAM used" value="—" icon={Cpu} />
          <MetricCard label="Temperature" value="—" icon={Cpu} />
        </div>

        <EmptyState
          icon={Cpu}
          title="No GPU detected"
          description="GPU monitoring requires a worker running on a machine with an NVIDIA GPU and NVML available. CPU-only benchmarks will still run."
        />
      </div>
    </div>
  );
}
