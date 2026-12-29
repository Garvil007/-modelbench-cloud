"""The API may only call a GPU available while a connected worker says so."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select

from app.api.v1 import benchmarks as benchmarks_api
from app.db.redis import redis_client
from app.db.session import AsyncSessionLocal
from app.main import app
from app.models import (
    BenchmarkJob,
    EngineType,
    GpuDevice,
    GpuMonitoringSample,
    InferenceEngine,
    ModelEntry,
)
from app.services import worker_status

PREFIX = "pytest-gpu-"


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.fixture(autouse=True)
async def separate_state(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Its own heartbeat keys, so a real worker does not affect the result."""
    monkeypatch.setattr(worker_status, "HEARTBEAT_KEY", f"pytest:{uuid.uuid4()}:{{queue}}")
    yield
    async with AsyncSessionLocal() as db:
        for table in (ModelEntry, InferenceEngine, GpuDevice):
            await db.execute(delete(table).where(table.name.startswith(PREFIX)))
        await db.commit()


async def _connect_gpu_worker() -> None:
    await redis_client.set(worker_status.HEARTBEAT_KEY.format(queue="gpu"), "1", ex=30)


async def _device(last_seen: timedelta) -> str:
    async with AsyncSessionLocal() as db:
        device = GpuDevice(name=f"{PREFIX}{uuid.uuid4()}", vendor="nvidia", device_index=0)
        db.add(device)
        await db.flush()
        db.add(
            GpuMonitoringSample(
                gpu_device_id=device.id,
                recorded_at=datetime.now(UTC) - last_seen,
                gpu_utilization_percent=50.0,
            )
        )
        await db.commit()
        return str(device.id)


async def _gpu_job() -> dict:
    async with AsyncSessionLocal() as db:
        engine = InferenceEngine(
            name=f"{PREFIX}{uuid.uuid4()}",
            engine_type=EngineType.TRANSFORMERS,
            model_path="sshleifer/tiny-gpt2",
            device="cuda",
        )
        model = ModelEntry(name=f"{PREFIX}{uuid.uuid4()}", provider="test")
        db.add_all([engine, model])
        await db.commit()
        return {
            "model_id": str(model.id),
            "inference_engine_id": str(engine.id),
            "input_tokens": 8,
            "output_tokens": 8,
        }


@pytest.mark.parametrize(
    ("last_seen", "is_available"), [(timedelta(seconds=5), True), (timedelta(minutes=5), False)]
)
async def test_gpu_is_available_only_while_it_reports(
    client: AsyncClient, last_seen: timedelta, is_available: bool
) -> None:
    device_id = await _device(last_seen)

    devices = (await client.get("/api/v1/gpu/devices")).json()["data"]
    snapshot = (await client.get(f"/api/v1/gpu/devices/{device_id}/snapshot")).json()["data"]
    history = await client.get(f"/api/v1/gpu/devices/{device_id}/history?minutes=30")

    assert next(d for d in devices if d["id"] == device_id)["is_available"] is is_available
    assert (snapshot["current"] is not None) is is_available
    assert history.status_code == 200
    assert len(history.json()["data"]) == 1


async def test_health_reports_connected_workers(client: AsyncClient) -> None:
    before = (await client.get("/api/v1/health")).json()["data"]
    await _connect_gpu_worker()
    after = (await client.get("/api/v1/health")).json()["data"]

    assert before["gpu_worker"] is False
    assert after["gpu_worker"] is True
    assert after["worker"] is False


async def test_gpu_job_is_refused_without_a_gpu_worker(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        benchmarks_api.celery_client, "send_task", lambda *a, **k: pytest.fail("dispatched")
    )
    payload = await _gpu_job()

    response = await client.post("/api/v1/benchmarks", json=payload)
    engine = await client.get(f"/api/v1/engines/{payload['inference_engine_id']}")

    assert response.status_code == 503
    assert response.json()["error"] == worker_status.GPU_WORKER_MISSING
    assert engine.json()["data"]["unavailable_reason"] == worker_status.GPU_WORKER_MISSING
    async with AsyncSessionLocal() as db:
        jobs = await db.scalar(
            select(func.count())
            .select_from(BenchmarkJob)
            .where(BenchmarkJob.model_id == uuid.UUID(payload["model_id"]))
        )
    assert jobs == 0


async def test_gpu_job_goes_to_the_gpu_queue(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict] = []

    class Result:
        id = "task"

    def send_task(name: str, **options: object) -> Result:
        sent.append(options)
        return Result()

    monkeypatch.setattr(benchmarks_api.celery_client, "send_task", send_task)
    payload = await _gpu_job()
    await _connect_gpu_worker()

    response = await client.post("/api/v1/benchmarks", json=payload)

    assert response.status_code == 201
    assert sent[0]["queue"] == "gpu"


async def test_engine_list_hides_addresses_and_keys(client: AsyncClient) -> None:
    engines = (await client.get("/api/v1/engines")).json()["data"]

    assert engines
    assert all("endpoint_url" not in e and "api_key" not in e for e in engines)
