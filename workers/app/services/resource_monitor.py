from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GpuSample:
    """One GPU's reading. Every metric past `index`/`name` is
    independently optional -- a None means this driver/card genuinely
    doesn't report that metric (e.g. power draw on many consumer cards),
    never a stand-in for a real value."""

    index: int
    name: str
    utilization_percent: float | None
    memory_total_mb: float | None
    memory_used_mb: float | None
    memory_available_mb: float | None
    temperature_c: float | None
    power_watts: float | None


@dataclass(frozen=True)
class CpuSample:
    cpu_percent: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None


@dataclass(frozen=True)
class GpuSampleResult:
    """`samples` is empty and `reason` explains why whenever there is no
    NVIDIA GPU to report on this machine -- a missing pynvml install, no
    driver, or zero devices are all distinct, real reasons, never
    collapsed into a fabricated "0% / 0MB" reading."""

    samples: list[GpuSample]
    reason: str | None


def sample_gpu() -> GpuSampleResult:
    """Queries every NVIDIA GPU on this machine via NVML (through the
    `pynvml` bindings). Returns an empty result with a human-readable
    reason if pynvml isn't installed, there's no NVIDIA driver, or NVML
    reports zero devices -- this is the one place "no GPU" is detected,
    so every caller gets the same, honest answer."""
    try:
        import pynvml
    except ImportError:
        return GpuSampleResult(samples=[], reason="pynvml is not installed")

    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return GpuSampleResult(samples=[], reason=f"NVML unavailable: {exc}")

    try:
        count = pynvml.nvmlDeviceGetCount()
        if count == 0:
            return GpuSampleResult(samples=[], reason="NVML reports zero NVIDIA devices")

        samples: list[GpuSample] = []
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")

            utilization_percent: float | None = None
            try:
                utilization_percent = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                pass

            memory_total_mb = memory_used_mb = memory_available_mb = None
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory_total_mb = mem.total / (1024 * 1024)
                memory_used_mb = mem.used / (1024 * 1024)
                memory_available_mb = mem.free / (1024 * 1024)
            except Exception:
                pass

            temperature_c: float | None = None
            try:
                temperature_c = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                pass

            power_watts: float | None = None
            try:
                power_watts = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except Exception:
                pass

            samples.append(
                GpuSample(
                    index=index,
                    name=name,
                    utilization_percent=utilization_percent,
                    memory_total_mb=memory_total_mb,
                    memory_used_mb=memory_used_mb,
                    memory_available_mb=memory_available_mb,
                    temperature_c=temperature_c,
                    power_watts=power_watts,
                )
            )
        return GpuSampleResult(samples=samples, reason=None)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def sample_cpu() -> CpuSample:
    """Best-effort CPU reading via psutil, which is always installed.
    `cpu_percent` is 0.0 on the very first call in a process (psutil
    needs a prior baseline) -- callers that sample repeatedly in the same
    process will get real, non-zero readings from the second call on."""
    try:
        import psutil
    except ImportError:
        return CpuSample(cpu_percent=None, memory_used_mb=None, memory_total_mb=None)

    cpu_percent = psutil.cpu_percent(interval=None)
    vmem = psutil.virtual_memory()
    return CpuSample(
        cpu_percent=cpu_percent,
        memory_used_mb=vmem.used / (1024 * 1024),
        memory_total_mb=vmem.total / (1024 * 1024),
    )
