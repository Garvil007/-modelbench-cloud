import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_current_user
from app.main import app
from app.models import User, UserRole

LOCAL = {"engine_type": "transformers", "model_path": "owner/model"}
REMOTE = {"engine_type": "vllm", "endpoint_url": "http://vllm:8000/v1"}


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


def _payload(**fields: object) -> dict:
    return {"name": f"engine-{uuid.uuid4()}", **fields}


async def test_a_registered_engine_is_listed_until_it_is_disabled(client: AsyncClient) -> None:
    payload = _payload(**REMOTE, api_key="env:ENGINE_API_KEY_VLLM", is_demo=True)

    created = await client.post("/api/v1/engines", json=payload)

    assert created.status_code == 201
    engine = created.json()["data"]
    assert (engine["name"], engine["is_demo"]) == (payload["name"], True)
    # Internal addresses and key names are not for browsers.
    assert "endpoint_url" not in engine and "api_key" not in engine

    async def listed(query: str = "") -> list[str]:
        return [e["id"] for e in (await client.get(f"/api/v1/engines{query}")).json()["data"]]

    assert engine["id"] in await listed()
    assert (await client.delete(f"/api/v1/engines/{engine['id']}")).status_code == 200
    assert engine["id"] not in await listed()
    # Old runs still need its name and demo label.
    assert engine["id"] in await listed("?include_disabled=true")

    again = await client.post("/api/v1/engines", json=payload)
    assert again.status_code == 409
    assert "disabled" in again.json()["error"]


async def test_gguf_methods_are_offered_for_llamacpp_only(client: AsyncClient) -> None:
    fields = {"engine_type": "llamacpp", "endpoint_url": "http://llama:8080"}
    created = await client.post("/api/v1/engines", json=_payload(**fields))
    assert created.status_code == 201
    assert created.json()["data"]["engine_type"] == "llamacpp"

    async def methods(engine_type: str) -> set[str]:
        url = f"/api/v1/quantization-comparisons/supported-configs?engine_type={engine_type}"
        return set((await client.get(url)).json()["data"]["supported_methods"])

    gguf = {"q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"}
    assert gguf < await methods("llamacpp")
    assert "awq" in await methods("vllm")
    for engine_type in ("transformers", "vllm", "sglang"):
        assert not gguf & await methods(engine_type)


@pytest.mark.parametrize(
    "fields",
    [
        {"engine_type": "transformers"},
        {**LOCAL, "endpoint_url": "http://vllm:8000"},
        {"engine_type": "vllm"},
        {"engine_type": "llamacpp"},
        {"engine_type": "vllm", "endpoint_url": "file:///etc/passwd"},
        {"engine_type": "sglang", "endpoint_url": "http://user:secret@host:1"},
        {**REMOTE, "api_key": "sk-a-real-key"},
        {**REMOTE, "api_key": "env:DATABASE_URL"},
        {**LOCAL, "device": "tpu"},
        {**LOCAL, "timeout_seconds": 0},
    ],
)
async def test_an_unusable_engine_is_refused(client: AsyncClient, fields: dict) -> None:
    response = await client.post("/api/v1/engines", json=_payload(**fields))
    assert response.status_code == 422
    assert "secret" not in response.text and "sk-a-real-key" not in response.text


async def test_only_administrators_change_engines(client: AsyncClient) -> None:
    member = User(id=uuid.uuid4(), email="member@test", role=UserRole.MEMBER, is_active=True)
    app.dependency_overrides[get_current_user] = lambda: member

    assert (await client.post("/api/v1/engines", json=_payload(**LOCAL))).status_code == 403
    assert (await client.delete(f"/api/v1/engines/{uuid.uuid4()}")).status_code == 403
