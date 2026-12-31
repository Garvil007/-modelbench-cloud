"use client";

import { useEffect, useState } from "react";
import { Cpu, Thermometer, Zap, MemoryStick } from "lucide-react";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type {
  CpuSnapshot,
  GpuDevice,
  GpuDeviceSnapshot,
  GpuMonitorStatus,
  GpuMonitoringSample,
} from "@/lib/gpu-types";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { MetricCard } from "@/components/data-display/metric-card";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { HistoryChart } from "@/components/gpu/history-chart";
import { JobUsage } from "@/components/gpu/job-usage";
import { TableRowsSkeleton } from "@/components/data-display/loading-state";
import { ErrorNote, Select } from "@/components/evaluation/shared";

const POLL_INTERVAL_MS = 5000;

function fmt(value: number | null, digits = 1, suffix = ""): string {
  return value == null ? "Unavailable" : `${value.toFixed(digits)}${suffix}`;
}

export default function GpuMonitorPage() {
  const [status, setStatus] = useState<GpuMonitorStatus | null>(null);
  const [devices, setDevices] = useState<GpuDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<GpuDeviceSnapshot | null>(null);
  const [history, setHistory] = useState<GpuMonitoringSample[]>([]);
  const [cpuSnapshot, setCpuSnapshot] = useState<CpuSnapshot | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [deviceError, setDeviceError] = useState<string | null>(null);

  useEffect(() => {
    async function loadBaseline() {
      const [gpuStatus, deviceList, cpu] = await Promise.all([
        apiFetch<GpuMonitorStatus>("/api/v1/gpu/status"),
        apiFetch<GpuDevice[]>("/api/v1/gpu/devices"),
        apiFetch<CpuSnapshot>("/api/v1/gpu/cpu/snapshot"),
      ]);
      setStatus(gpuStatus);
      setDevices(deviceList);
      setCpuSnapshot(cpu);
      if (deviceList.length > 0) setSelectedDeviceId((prev) => prev ?? deviceList[0].id);
      setLoadError(null);
    }
    function refresh() {
      loadBaseline().catch((caught: unknown) =>
        setLoadError(errorMessage(caught, "GPU status could not be loaded"))
      );
    }
    refresh();
    const id = setInterval(refresh, POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (!selectedDeviceId) return;
    let cancelled = false;

    async function loadDevice() {
      const [snap, hist] = await Promise.all([
        apiFetch<GpuDeviceSnapshot>(`/api/v1/gpu/devices/${selectedDeviceId}/snapshot`),
        apiFetch<GpuMonitoringSample[]>(
          `/api/v1/gpu/devices/${selectedDeviceId}/history?minutes=30`
        ),
      ]);
      if (!cancelled) {
        setSnapshot(snap);
        setHistory(hist);
        setDeviceError(null);
      }
    }

    function refresh() {
      loadDevice().catch((caught: unknown) => {
        if (cancelled) return;
        // An old reading must not pass for a live one.
        setSnapshot(null);
        setDeviceError(errorMessage(caught, "The GPU readings could not be loaded"));
      });
    }
    refresh();
    const id = setInterval(refresh, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [selectedDeviceId]);

  const noGpu = status != null && !status.gpu_available;

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="GPU Monitor"
        description="Hardware utilization, as the worker measures it."
      />

      <div className="flex flex-col gap-6 px-4 pb-6 sm:px-6">
        {(loadError ?? deviceError) && <ErrorNote>{loadError ?? deviceError}</ErrorNote>}
        {!status && !loadError && <TableRowsSkeleton rows={3} />}
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <MetricCard
            label="GPU utilization"
            value={fmt(snapshot?.current?.gpu_utilization_percent ?? null, 0, "%")}
            icon={Cpu}
          />
          <MetricCard
            label="VRAM used"
            value={
              snapshot?.current?.gpu_memory_used_mb != null
                ? `${(snapshot.current.gpu_memory_used_mb / 1024).toFixed(1)} / ${((snapshot.current.gpu_memory_total_mb ?? 0) / 1024).toFixed(1)} GB`
                : "Unavailable"
            }
            icon={MemoryStick}
          />
          <MetricCard
            label="Temperature"
            value={fmt(snapshot?.current?.gpu_temperature_c ?? null, 0, "°C")}
            icon={Thermometer}
          />
          <MetricCard
            label="Power draw"
            value={fmt(snapshot?.current?.power_watts ?? null, 0, "W")}
            icon={Zap}
          />
        </div>

        {noGpu ? (
          <EmptyState
            icon={Cpu}
            title="No NVIDIA GPU detected"
            description={
              status?.reason ??
              "GPU monitoring requires a worker running on a machine with an NVIDIA GPU and NVML available."
            }
          />
        ) : null}

        {devices.length > 0 && (
          <Card>
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle>Device</CardTitle>
              <div className="w-64">
                <Select
                  aria-label="GPU"
                  value={selectedDeviceId ?? ""}
                  onChange={(e) => setSelectedDeviceId(e.target.value)}
                >
                  {devices.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} {d.device_index != null ? `#${d.device_index}` : ""}
                    </option>
                  ))}
                </Select>
              </div>
            </CardHeader>
            <CardContent className="flex flex-col gap-2 text-sm">
              {snapshot && (
                <>
                  <p>
                    Vendor: <span className="font-medium">{snapshot.device.vendor}</span>{" "}
                    · Memory:{" "}
                    <span className="font-medium">
                      {fmt(snapshot.device.memory_gb, 1, " GB")}
                    </span>
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Highest recorded values: utilization{" "}
                    {fmt(snapshot.peak.peak_gpu_utilization_percent, 0, "%")}, memory{" "}
                    {snapshot.peak.peak_gpu_memory_used_mb != null
                      ? `${(snapshot.peak.peak_gpu_memory_used_mb / 1024).toFixed(1)} GB`
                      : "Unavailable"}
                    , temperature {fmt(snapshot.peak.peak_gpu_temperature_c, 0, "°C")},
                    power {fmt(snapshot.peak.peak_power_watts, 0, "W")}
                  </p>
                </>
              )}
            </CardContent>
          </Card>
        )}

        {history.length > 0 && (
          <div className="grid gap-4 lg:grid-cols-2">
            <HistoryChart
              title="GPU utilization, last 30 minutes"
              samples={history}
              value={(sample) => sample.gpu_utilization_percent}
              format={(value) => `${value.toFixed(0)}%`}
              max={100}
            />
            <HistoryChart
              title="GPU memory in use, last 30 minutes"
              samples={history}
              value={(sample) => sample.gpu_memory_used_mb}
              format={(value) => `${(value / 1024).toFixed(1)} GB`}
              max={history.at(-1)?.gpu_memory_total_mb ?? undefined}
            />
          </div>
        )}

        <Card>
          <CardHeader>
            <CardTitle className="text-sm font-medium">Worker CPU and memory</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-6 text-sm">
            <span>
              CPU:{" "}
              <span className="font-semibold">
                {fmt(cpuSnapshot?.cpu_percent ?? null, 0, "%")}
              </span>
            </span>
            <span>
              RAM:{" "}
              <span className="font-semibold">
                {cpuSnapshot?.memory_used_mb != null
                  ? `${(cpuSnapshot.memory_used_mb / 1024).toFixed(1)} / ${((cpuSnapshot.memory_total_mb ?? 0) / 1024).toFixed(1)} GB`
                  : "Unavailable"}
              </span>
            </span>
          </CardContent>
        </Card>

        <JobUsage />
      </div>
    </div>
  );
}
