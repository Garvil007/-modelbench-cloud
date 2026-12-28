import pytest

from app.engines import EngineConfig, ResourceUsage
from app.engines.types import EngineType
from app.tasks.gpu_summary import summarize_samples, uses_worker_gpu


def row(device: str, used: float | None, utilization: float | None = 50) -> dict:
    return {
        "device_id": device,
        "device_name": f"GPU {device}",
        "used_mb": used,
        "total_mb": 10_000,
        "utilization": utilization,
    }


def test_summary_describes_the_device_that_held_the_model():
    summary = summarize_samples(
        [row("idle", 100, 0), row("busy", 8000, 90), row("busy", 9000, 70), row("idle", 100, 0)]
    )
    assert summary == {
        "device_name": "GPU busy",
        "peak_memory_mb": 9000,
        "peak_memory_percent": 90,
        "avg_utilization_percent": 80,
        "samples": 2,
    }


def test_missing_readings_stay_missing():
    assert summarize_samples([]) is None
    assert summarize_samples([row("a", None)]) is None
    summary = summarize_samples([row("a", 100, None)])
    assert summary is not None and summary["avg_utilization_percent"] is None


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://localhost:8001", True),
        ("http://host.docker.internal:8001/v1", True),
        ("http://gpu-server.example:8001", False),
        (None, False),
    ],
)
def test_remote_server_only_uses_the_worker_gpu_on_the_same_machine(endpoint, expected):
    config = EngineConfig(engine_type=EngineType.VLLM, name="v", endpoint_url=endpoint)
    assert uses_worker_gpu(config, ResourceUsage()) is expected


def test_local_model_without_gpu_memory_ran_on_the_cpu():
    config = EngineConfig(engine_type=EngineType.TRANSFORMERS, name="t")
    assert uses_worker_gpu(config, ResourceUsage()) is False
    assert uses_worker_gpu(config, ResourceUsage(gpu_memory_mb=500)) is True
