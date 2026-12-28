export interface GpuDevice {
  id: string;
  name: string;
  vendor: string;
  memory_gb: number | null;
  compute_capability: string | null;
  device_index: number | null;
  is_available: boolean;
  created_at: string;
}

export interface GpuMonitoringSample {
  recorded_at: string;
  gpu_utilization_percent: number | null;
  gpu_memory_total_mb: number | null;
  gpu_memory_used_mb: number | null;
  gpu_memory_available_mb: number | null;
  gpu_temperature_c: number | null;
  power_watts: number | null;
  cpu_percent: number | null;
  cpu_memory_used_mb: number | null;
  cpu_memory_total_mb: number | null;
}

export interface GpuPeakMetrics {
  peak_gpu_utilization_percent: number | null;
  peak_gpu_memory_used_mb: number | null;
  peak_gpu_temperature_c: number | null;
  peak_power_watts: number | null;
  since: string | null;
}

export interface GpuDeviceSnapshot {
  device: GpuDevice;
  current: GpuMonitoringSample | null;
  peak: GpuPeakMetrics;
}

export interface CpuSnapshot {
  recorded_at: string | null;
  cpu_percent: number | null;
  memory_used_mb: number | null;
  memory_total_mb: number | null;
}

export interface GpuMonitorStatus {
  gpu_available: boolean;
  device_count: number;
  reason: string | null;
  last_sample_at: string | null;
}

export interface JobResourceUsage {
  benchmark_job_id: string;
  samples: GpuMonitoringSample[];
  peak: GpuPeakMetrics;
}
