import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.mark.asyncio
async def test_create_and_list_model() -> None:
    transport = ASGITransport(app=app)
    unique_name = f"test-model-{uuid.uuid4()}"
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        create_response = await client.post(
            "/api/v1/models",
            json={"name": unique_name, "provider": "test-provider", "context_length": 4096},
        )
        assert create_response.status_code == 201
        created = create_response.json()
        assert created["success"] is True
        assert created["data"]["name"] == unique_name

        list_response = await client.get("/api/v1/models", params={"limit": 200})
        assert list_response.status_code == 200
        names = [m["name"] for m in list_response.json()["data"]]
        assert unique_name in names


@pytest.mark.asyncio
async def test_duplicate_model_returns_conflict() -> None:
    transport = ASGITransport(app=app)
    unique_name = f"test-model-{uuid.uuid4()}"
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {"name": unique_name, "provider": "test-provider"}
        first = await client.post("/api/v1/models", json=payload)
        assert first.status_code == 201

        second = await client.post("/api/v1/models", json=payload)
        assert second.status_code == 409
        assert second.json()["success"] is False


@pytest.mark.asyncio
async def test_create_model_validation_error() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/models", json={"name": ""})
        assert response.status_code == 422
        body = response.json()
        assert body["success"] is False
        assert "Validation error" in body["error"]
