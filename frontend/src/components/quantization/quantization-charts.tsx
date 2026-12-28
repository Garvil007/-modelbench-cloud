"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { QuantizationComparisonRow } from "@/lib/quantization-types";
import { QUANTIZATION_METHOD_LABELS } from "@/lib/quantization-types";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const BAR_COLOR = "#6366f1";

interface QuantizationChartsProps {
  rows: QuantizationComparisonRow[];
}

function label(quantization: string): string {
  return (
    QUANTIZATION_METHOD_LABELS[quantization as keyof typeof QUANTIZATION_METHOD_LABELS] ??
    quantization.toUpperCase()
  );
}

function ChartCard({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
      </CardHeader>
      <CardContent className="h-64">{children}</CardContent>
    </Card>
  );
}

export function QuantizationCharts({ rows }: QuantizationChartsProps) {
  const supported = rows.filter((r) => r.supported);
  if (supported.length === 0) return null;

  const memoryData = supported
    .filter((r) => r.peak_gpu_memory_mb != null)
    .map((r) => ({ quantization: label(r.quantization), "Peak GPU memory (MB)": r.peak_gpu_memory_mb }));

  const throughputData = supported
    .filter((r) => r.throughput_tokens_per_sec != null)
    .map((r) => ({
      quantization: label(r.quantization),
      "Throughput (tok/s)": r.throughput_tokens_per_sec,
    }));

  const latencyData = supported
    .filter((r) => r.latency_p95_ms != null)
    .map((r) => ({ quantization: label(r.quantization), "P95 latency (ms)": r.latency_p95_ms }));

  const diskData = supported
    .filter((r) => r.model_size_disk_gb != null)
    .map((r) => ({ quantization: label(r.quantization), "Model size (GB)": r.model_size_disk_gb }));

  const qualityVsPerf = supported
    .filter((r) => r.quality_score != null && r.throughput_tokens_per_sec != null)
    .map((r) => ({
      quantization: label(r.quantization),
      throughput: r.throughput_tokens_per_sec,
      quality: (r.quality_score ?? 0) * 100,
    }));

  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
      {memoryData.length > 0 && (
        <ChartCard title="Peak GPU memory by quantization">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={memoryData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="quantization" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="Peak GPU memory (MB)" fill={BAR_COLOR} />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      )}

      {throughputData.length > 0 && (
        <ChartCard title="Throughput by quantization">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={throughputData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="quantization" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="Throughput (tok/s)" fill="#10b981" />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      )}

      {latencyData.length > 0 && (
        <ChartCard title="P95 latency by quantization">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={latencyData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="quantization" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="P95 latency (ms)" fill="#f97316" />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      )}

      {diskData.length > 0 && (
        <ChartCard title="Model size on disk by quantization">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={diskData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="quantization" />
              <YAxis />
              <Tooltip />
              <Bar dataKey="Model size (GB)" fill="#ec4899" />
            </BarChart>
          </ResponsiveContainer>
        </ChartCard>
      )}

      {qualityVsPerf.length > 0 && (
        <ChartCard title="Quality vs. throughput">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="throughput"
                name="Throughput (tok/s)"
                type="number"
                label={{ value: "Throughput (tok/s)", position: "insideBottom", offset: -5 }}
              />
              <YAxis
                dataKey="quality"
                name="Quality score (%)"
                type="number"
                domain={[0, 100]}
                label={{ value: "Quality (%)", angle: -90, position: "insideLeft" }}
              />
              <ZAxis range={[120, 120]} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Legend />
              <Scatter name="Quantization methods" data={qualityVsPerf} fill="#0ea5e9" />
            </ScatterChart>
          </ResponsiveContainer>
        </ChartCard>
      )}
    </div>
  );
}
