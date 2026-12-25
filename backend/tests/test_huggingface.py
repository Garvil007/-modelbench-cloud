import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.tables import ModelEntry

HF_TEST_MODEL_ID = "openai-community/gpt2"


async def _delete_model_by_hf_id(hf_model_id: str) -> None:
    async with AsyncSessionLocal() as session:
        await session.execute(delete(ModelEntry).where(ModelEntry.hf_model_id == hf_model_id))
        await session.commit()


@pytest.mark.asyncio
async def test_search_huggingface_models_returns_real_results() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/huggingface/models", params={"q": "gpt2", "limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    data = body["data"]
    assert data["items"], "expected at least one real Hugging Face search result"
    assert all("hf_model_id" in item for item in data["items"])


@pytest.mark.asyncio
async def test_search_huggingface_models_filters_by_task() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v1/huggingface/models",
            params={"q": "bert", "task": "text-classification", "limit": 10},
        )

    assert response.status_code == 200
    items = response.json()["data"]["items"]
    assert all(item["task"] == "text-classification" for item in items if item["task"])


@pytest.mark.asyncio
async def test_get_huggingface_model_detail_returns_real_metadata() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/api/v1/huggingface/models/{HF_TEST_MODEL_ID}")

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["hf_model_id"] == HF_TEST_MODEL_ID
    assert data["parameters_billion"] is not None
    assert data["parameters_estimated"] is False, "gpt2 exposes safetensors, so this must be exact"
    assert data["estimated_memory_gb"] is not None
    assert isinstance(data["sibling_files"], list) and data["sibling_files"]


@pytest.mark.asyncio
async def test_get_huggingface_model_detail_not_found() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/v1/huggingface/models/openai-community/this-model-does-not-exist-xyz"
        )

    assert response.status_code == 404
    assert response.json()["success"] is False


@pytest.mark.asyncio
async def test_register_model_from_huggingface_and_reject_duplicate() -> None:
    await _delete_model_by_hf_id(HF_TEST_MODEL_ID)
    transport = ASGITransport(app=app)

    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post(
                "/api/v1/models/from-huggingface", json={"hf_model_id": HF_TEST_MODEL_ID}
            )
            assert first.status_code == 201
            registered = first.json()["data"]
            assert registered["source"] == "huggingface"
            assert registered["hf_model_id"] == HF_TEST_MODEL_ID
            assert registered["architecture"] == "GPT2LMHeadModel"

            second = await client.post(
                "/api/v1/models/from-huggingface", json={"hf_model_id": HF_TEST_MODEL_ID}
            )
            assert second.status_code == 409

            listed = await client.get("/api/v1/models", params={"limit": 200})
            hf_ids = [m["hf_model_id"] for m in listed.json()["data"]]
            assert HF_TEST_MODEL_ID in hf_ids
    finally:
        await _delete_model_by_hf_id(HF_TEST_MODEL_ID)
