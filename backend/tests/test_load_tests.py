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
            model = ModelEntry(name=f"load-test-model-{uuid.uuid4()}", provider="test")
            db.add(model)
        engine = (await db.execute(select(InferenceEngine))).scalars().first()
        if engine is None:
            engine = InferenceEngine(name=f"load-test-engine-{uuid.uuid4()}")
            db.add(engine)
        await db.commit()
        await db.refresh(model)
        await db.refresh(engine)
        return str(model.id), str(engine.id)


@pytest.mark.asyncio
async def test_concurrency_options_capped_to_hardware() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/load-tests/concurrency-options")
        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert isinstance(body["data"], list)
        assert body["data"] == sorted(body["data"])
        assert 1 in body["data"]


@pytest.mark.asyncio
async def test_load_test_lifecycle() -> None:
    model_id, engine_id = await _ensure_model_and_engine()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        create_response = await client.post(
            "/api/v1/load-tests",
            json={
                "model_id": model_id,
                "inference_engine_id": engine_id,
                "concurrency_levels": [1, 2, 4],
                "input_tokens": 16,
                "output_tokens": 16,
                "num_requests": 2,
            },
        )
        assert create_response.status_code == 201
        load_test = create_response.json()["data"]
        assert load_test["concurrency_levels"] == [1, 2, 4]
        assert load_test["status"] in {"pending", "queued"}
        load_test_id = load_test["id"]

        get_response = await client.get(f"/api/v1/load-tests/{load_test_id}")
        assert get_response.status_code == 200
        assert get_response.json()["data"]["id"] == load_test_id

        results_response = await client.get(f"/api/v1/load-tests/{load_test_id}/results")
        assert results_response.status_code == 200
        assert results_response.json()["data"]["load_test"]["id"] == load_test_id

        cancel_response = await client.post(f"/api/v1/load-tests/{load_test_id}/cancel")
        assert cancel_response.status_code in {200, 409}


@pytest.mark.asyncio
async def test_load_test_rejects_duplicate_and_out_of_range_levels() -> None:
    model_id, engine_id = await _ensure_model_and_engine()
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/load-tests",
            json={
                "model_id": model_id,
                "inference_engine_id": engine_id,
                "concurrency_levels": [2, 2, 4],
                "input_tokens": 16,
                "output_tokens": 16,
            },
        )
        assert response.status_code == 201
        assert response.json()["data"]["concurrency_levels"] == [2, 4]

        bad_response = await client.post(
            "/api/v1/load-tests",
            json={
                "model_id": model_id,
                "inference_engine_id": engine_id,
                "concurrency_levels": [0],
                "input_tokens": 16,
                "output_tokens": 16,
            },
        )
        assert bad_response.status_code == 422


@pytest.mark.asyncio
async def test_get_nonexistent_load_test_returns_404() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/api/v1/load-tests/{uuid.uuid4()}")
        assert response.status_code == 404
        assert response.json()["success"] is False
