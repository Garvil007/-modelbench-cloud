"use client";

import { useEffect, useState } from "react";
import { Cpu, Thermometer, Zap, MemoryStick } from "lucide-react";
import {
  Line,
  LineChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { errorMessage } from "@/hooks/use-api";
import { apiFetch } from "@/lib/api-client";
import type {
  CpuSnapshot,
  GpuDevice,
  GpuDeviceSnapshot,
  GpuMonitorStatus,
  GpuMonitoringSample,
  JobResourceUsage,
} from "@/lib/gpu-types";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState } from "@/components/data-display/empty-state";
import { MetricCard } from "@/components/data-display/metric-card";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";

const POLL_INTERVAL_MS = 5000;

function fmt(value: number | null, digits = 1, suffix = ""): string {
  return value == null ? "Unavailable" : `${value.toFixed(digits)}${suffix}`;
}

function fmtTime(iso: string): string {
  return new Date(iso).toLocaleTimeString();
}

export default function GpuMonitorPage() {
  const [status, setStatus] = useState<GpuMonitorStatus | null>(null);
  const [devices, setDevices] = useState<GpuDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<GpuDeviceSnapshot | null>(null);
  const [history, setHistory] = useState<GpuMonitoringSample[]>([]);
  const [cpuSnapshot, setCpuSnapshot] = useState<CpuSnapshot | null>(null);
  const [jobIdInput, setJobIdInput] = useState("");
  const [jobUsage, setJobUsage] = useState<JobResourceUsage | null>(null);
  const [jobLookupError, setJobLookupError] = useState<string | null>(null);

  const [loadError, setLoadError] = useState<string | null>(null);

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
      }
    }

    function refresh() {
      loadDevice().catch(() => {
        // An old reading must not pass for a live one.
        if (!cancelled) setSnapshot(null);
      });
    }
    refresh();
    const id = setInterval(refresh, POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [selectedDeviceId]);

  async function lookupJobUsage() {
    setJobLookupError(null);
    setJobUsage(null);
    if (!jobIdInput.trim()) return;
    try {
      const usage = await apiFetch<JobResourceUsage>(
        `/api/v1/gpu/jobs/${jobIdInput.trim()}/usage`
      );
      setJobUsage(usage);
    } catch {
      setJobLookupError("No resource samples found for that job id.");
    }
  }

  const chartData = history.map((s) => ({
    time: fmtTime(s.recorded_at),
    "GPU utilization (%)": s.gpu_utilization_percent,
    "Memory used (MB)": s.gpu_memory_used_mb,
  }));

  const noGpu = status != null && !status.gpu_available;

  return (
    <div className="flex flex-1 flex-col gap-6">
      <PageHeader
        title="GPU Monitor"
        description="Live hardware utilization, reported by the worker's NVML monitoring service."
      />

      <div className="flex flex-col gap-6 px-6">
        {loadError && (
          <p
            role="alert"
            className="rounded-lg bg-destructive/10 p-2.5 text-sm text-destructive"
          >
            {loadError}
          </p>
        )}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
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
              <select
                className="h-9 rounded-md border bg-background px-3 text-sm"
                value={selectedDeviceId ?? ""}
                onChange={(e) => setSelectedDeviceId(e.target.value)}
              >
                {devices.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} {d.device_index != null ? `#${d.device_index}` : ""}
                  </option>
                ))}
              </select>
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
                    Peak (historical, distinct from the current reading above):
                    utilization {fmt(snapshot.peak.peak_gpu_utilization_percent, 0, "%")},
                    memory{" "}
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

        {chartData.length > 0 && (
          <Card>
            <CardHeader>
              <CardTitle className="text-sm font-medium">
                GPU &amp; memory utilization over time (last 30 min)
              </CardTitle>
            </CardHeader>
            <CardContent className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="time" />
                  <YAxis yAxisId="left" />
                  <YAxis yAxisId="right" orientation="right" />
                  <Tooltip />
                  <Legend />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="GPU utilization (%)"
                    stroke="#6366f1"
                    dot={false}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="Memory used (MB)"
                    stroke="#f97316"
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        )}

        <Card>
          <CardHeader>
            <CardTitle className="text-sm font-medium">CPU (always available)</CardTitle>
          </CardHeader>
          <CardContent className="flex gap-6 text-sm">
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

        <Card>
          <CardHeader>
            <CardTitle className="text-sm font-medium">
              Benchmark-specific resource usage
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            <div className="flex items-end gap-2">
              <div className="flex flex-col gap-1.5">
                <Label>Benchmark job ID</Label>
                <Input
                  value={jobIdInput}
                  onChange={(e) => setJobIdInput(e.target.value)}
                  placeholder="e.g. 3fae1c2a-..."
                  className="w-80"
                />
              </div>
              <Button onClick={lookupJobUsage}>Look up</Button>
            </div>
            {jobLookupError && (
              <p className="text-sm text-destructive">{jobLookupError}</p>
            )}
            {jobUsage && (
              <div className="text-sm">
                <p>
                  {jobUsage.samples.length} sample(s) captured while this job was running.
                  Peak memory: {fmt(jobUsage.peak.peak_gpu_memory_used_mb, 0, " MB")},
                  peak utilization:{" "}
                  {fmt(jobUsage.peak.peak_gpu_utilization_percent, 0, "%")}.
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
