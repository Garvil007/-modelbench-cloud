import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.tables import InferenceEngine, ModelEntry


async def _ensure_model_and_engine() -> tuple[str, str]:
    async with AsyncSessionLocal() as db:
        model = (await db.execute(select(ModelEntry))).scalars().first()
        if model is None:
            model = ModelEntry(name=f"bench-test-model-{uuid.uuid4()}", provider="test")
            db.add(model)
        engine = (await db.execute(select(InferenceEngine))).scalars().first()
        if engine is None:
            engine = InferenceEngine(name=f"bench-test-engine-{uuid.uuid4()}")
            db.add(engine)
        await db.commit()
        await db.refresh(model)
        await db.refresh(engine)
        return str(model.id), str(engine.id)


@pytest.mark.asyncio
async def test_benchmark_job_lifecycle() -> None:
    model_id, engine_id = await _ensure_model_and_engine()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        create_response = await client.post(
            "/api/v1/benchmarks",
            json={
                "model_id": model_id,
                "inference_engine_id": engine_id,
                "input_tokens": 32,
                "output_tokens": 16,
                "batch_size": 1,
                "concurrency": 1,
            },
        )
        assert create_response.status_code == 201
        job = create_response.json()["data"]
        assert job["status"] in {"pending", "queued"}
        job_id = job["id"]

        get_response = await client.get(f"/api/v1/benchmarks/{job_id}")
        assert get_response.status_code == 200
        assert get_response.json()["data"]["id"] == job_id

        results_response = await client.get(f"/api/v1/benchmarks/{job_id}/results")
        assert results_response.status_code == 200
        assert results_response.json()["data"]["job"]["id"] == job_id

        cancel_response = await client.post(f"/api/v1/benchmarks/{job_id}/cancel")
        assert cancel_response.status_code in {200, 409}


@pytest.mark.asyncio
async def test_get_nonexistent_benchmark_returns_404() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/api/v1/benchmarks/{uuid.uuid4()}")
        assert response.status_code == 404
        assert response.json()["success"] is False


@pytest.mark.asyncio
async def test_list_gpu_devices() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/gpu/devices")
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert isinstance(body["data"], list)
