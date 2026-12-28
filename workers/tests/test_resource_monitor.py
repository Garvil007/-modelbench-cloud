import sys
import types

import pytest

from app.services import resource_monitor


def test_sample_gpu_reports_not_installed_when_pynvml_missing(monkeypatch):
    """Simulates a dev machine with no pynvml package at all by making the
    import raise, without needing pynvml to be genuinely absent."""
    monkeypatch.setitem(sys.modules, "pynvml", None)

    result = resource_monitor.sample_gpu()

    assert result.samples == []
    assert result.reason is not None


def test_sample_gpu_reports_zero_devices(monkeypatch):
    fake_pynvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: 0,
        nvmlShutdown=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    result = resource_monitor.sample_gpu()

    assert result.samples == []
    assert "zero" in (result.reason or "").lower()


def test_sample_gpu_reports_nvml_init_failure(monkeypatch):
    def failing_init():
        raise RuntimeError("driver not loaded")

    fake_pynvml = types.SimpleNamespace(nvmlInit=failing_init, nvmlShutdown=lambda: None)
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    result = resource_monitor.sample_gpu()

    assert result.samples == []
    assert "NVML unavailable" in (result.reason or "")


def test_sample_gpu_returns_full_reading_from_mocked_nvml(monkeypatch):
    class FakeUtil:
        gpu = 42.0

    class FakeMem:
        total = 24 * 1024**3
        used = 10 * 1024**3
        free = 14 * 1024**3

    fake_pynvml = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f"handle-{i}",
        nvmlDeviceGetName=lambda h: b"NVIDIA GeForce RTX 4090",
        nvmlDeviceGetUtilizationRates=lambda h: FakeUtil(),
        nvmlDeviceGetMemoryInfo=lambda h: FakeMem(),
        nvmlDeviceGetTemperature=lambda h, t: 65.0,
        nvmlDeviceGetPowerUsage=lambda h: 280_000,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    result = resource_monitor.sample_gpu()

    assert result.reason is None
    assert len(result.samples) == 1
    sample = result.samples[0]
    assert sample.name == "NVIDIA GeForce RTX 4090"
    assert sample.utilization_percent == 42.0
    assert sample.memory_total_mb == pytest.approx(24 * 1024)
    assert sample.memory_used_mb == pytest.approx(10 * 1024)
    assert sample.memory_available_mb == pytest.approx(14 * 1024)
    assert sample.temperature_c == 65.0
    assert sample.power_watts == pytest.approx(280.0)


def test_sample_gpu_leaves_metric_null_when_one_call_fails(monkeypatch):
    """Power draw is unsupported on many cards -- a failure there must not
    drop the whole sample, and must never be guessed."""

    class FakeUtil:
        gpu = 10.0

    class FakeMem:
        total = 8 * 1024**3
        used = 2 * 1024**3
        free = 6 * 1024**3

    def failing_power(handle):
        raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")

    fake_pynvml = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f"handle-{i}",
        nvmlDeviceGetName=lambda h: "GTX 1050",
        nvmlDeviceGetUtilizationRates=lambda h: FakeUtil(),
        nvmlDeviceGetMemoryInfo=lambda h: FakeMem(),
        nvmlDeviceGetTemperature=lambda h, t: 55.0,
        nvmlDeviceGetPowerUsage=failing_power,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    result = resource_monitor.sample_gpu()

    assert len(result.samples) == 1
    assert result.samples[0].power_watts is None
    assert result.samples[0].utilization_percent == 10.0


def test_sample_cpu_returns_real_psutil_reading():
    sample = resource_monitor.sample_cpu()

    assert sample.cpu_percent is not None
    assert sample.memory_total_mb is not None
    assert sample.memory_used_mb is not None
    assert sample.memory_used_mb <= sample.memory_total_mb
