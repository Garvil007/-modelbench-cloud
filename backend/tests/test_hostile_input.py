"""Input that passes a naive schema but that the database cannot store, or that
only fails when requests overlap. None of it may end in a server error."""

import asyncio
import socket
import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.api.v1 import benchmarks, inference, load_tests, quantization
from app.crud import crud
from app.main import app

HUGE = 10**22


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test/api/v1/"
    ) as http:
        yield http


@pytest.fixture
def no_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    async def skip(*args: object) -> None:
        return None

    async def options(*args: object) -> dict[str, str]:
        return {}

    for module in (benchmarks, load_tests, quantization):
        monkeypatch.setattr(module, "dispatch_job", skip)
        monkeypatch.setattr(module, "dispatch_options", options)
    monkeypatch.setattr(benchmarks.celery_client.control, "revoke", lambda *a, **k: None)


def _model(**fields: object) -> dict:
    return {"name": f"model-{uuid.uuid4()}", "provider": "test", **fields}


def _engine(**fields: object) -> dict:
    return {
        "name": f"engine-{uuid.uuid4()}",
        "engine_type": "vllm",
        "endpoint_url": "http://engine:9000/v1",
        **fields,
    }


async def _run_payload(client: AsyncClient) -> dict:
    model = (await client.post("models", json=_model())).json()["data"]
    engine = (await client.post("engines", json=_engine())).json()["data"]
    return {
        "model_id": model["id"],
        "inference_engine_id": engine["id"],
        "input_tokens": 8,
        "output_tokens": 8,
    }


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "   "},
        {"provider": "\t"},
        {"name": "a\x00b"},
        {"description": "\x00"},
        {"context_length": 2**40},
    ],
)
async def test_model_that_cannot_be_stored_is_refused(client: AsyncClient, fields: dict) -> None:
    response = await client.post("models", json=_model(**fields))
    assert response.status_code == 422
    assert response.json()["success"] is False


@pytest.mark.parametrize("number", ["1e400", "Infinity", "NaN"])
async def test_infinite_model_size_does_not_break_the_model_list(
    client: AsyncClient, number: str
) -> None:
    body = f'{{"name": "m-{uuid.uuid4()}", "provider": "test", "parameters_billion": {number}}}'
    response = await client.post(
        "models", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert (await client.get("models")).status_code == 200


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "  "},
        {"name": "a\x00"},
        {"endpoint_url": "http://engine:99999/v1"},
        {"endpoint_url": "http://engine/\x00"},
    ],
)
async def test_engine_that_cannot_work_is_refused(client: AsyncClient, fields: dict) -> None:
    assert (await client.post("engines", json=_engine(**fields))).status_code == 422


@pytest.mark.parametrize(
    "path",
    ["models", "benchmarks", "load-tests", "quantization-comparisons", "evaluations", "reports"],
)
async def test_page_far_out_of_range_is_refused(client: AsyncClient, path: str) -> None:
    assert (await client.get(path, params={"skip": HUGE})).status_code == 422


@pytest.mark.parametrize("key", ["extra", "json_schema"])
async def test_deeply_nested_dataset_is_refused(client: AsyncClient, key: str) -> None:
    nested = '{"properties": {"a": ' * 300 + "{}" + "}}" * 300
    line = f'{{"prompt": "a", "metadata": {{"{key}": {nested}}}}}'
    response = await client.post(
        "evaluation-datasets", json={"name": f"deep-{uuid.uuid4()}", "jsonl": line}
    )
    assert response.status_code == 422
    assert "nested" in response.json()["error"]


async def test_null_character_in_a_search_is_refused(client: AsyncClient) -> None:
    assert (await client.get("reports", params={"search": "\x00"})).status_code == 422


@pytest.mark.parametrize("field", ["configuration_id", "gpu_device_id"])
async def test_run_with_an_unknown_reference_is_not_found(
    client: AsyncClient, no_dispatch: None, field: str
) -> None:
    payload = await _run_payload(client)
    response = await client.post("benchmarks", json={**payload, field: str(uuid.uuid4())})
    assert response.status_code == 404


async def test_history_of_an_unknown_gpu_is_not_found(client: AsyncClient) -> None:
    assert (await client.get(f"gpu/devices/{uuid.uuid4()}/history")).status_code == 404


@pytest.mark.parametrize(("path", "make"), [("models", _model), ("engines", _engine)])
async def test_identical_requests_at_the_same_time_create_one(
    client: AsyncClient, path: str, make: object
) -> None:
    payload = make()  # type: ignore[operator]
    responses: list[Response] = await asyncio.gather(
        *(client.post(path, json=payload) for _ in range(6))
    )
    assert sorted(r.status_code for r in responses) == [201, 409, 409, 409, 409, 409]


@pytest.mark.parametrize(
    ("path", "fields"),
    [
        ("benchmarks", {}),
        ("load-tests", {"concurrency_levels": [1]}),
        ("quantization-comparisons", {"quantization_methods": ["fp16"]}),
    ],
)
async def test_cancelling_records_when_and_works_once(
    client: AsyncClient, no_dispatch: None, path: str, fields: dict
) -> None:
    payload = {**await _run_payload(client), **fields}
    created = await client.post(path, json=payload)
    assert created.status_code == 201, created.text
    url = f"{path}/{created.json()['data']['id']}/cancel"

    responses = await asyncio.gather(*(client.post(url) for _ in range(3)))

    assert sorted(r.status_code for r in responses) == [200, 409, 409]
    cancelled = next(r for r in responses if r.status_code == 200).json()["data"]
    assert cancelled["status"] == "cancelled"
    assert cancelled["completed_at"] is not None


@pytest.mark.parametrize("error", [ConnectionRefusedError(), socket.gaierror()])
async def test_unreachable_database_is_reported_as_temporary(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    async def unreachable(*args: object) -> None:
        raise error

    monkeypatch.setattr(crud, "list_models", unreachable)
    response = await client.get("models")
    assert response.status_code == 503
    assert "temporarily" in response.json()["error"]


async def test_playground_reports_an_unreachable_queue(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise ConnectionError("redis is down")

    payload = await _run_payload(client)
    monkeypatch.setattr(inference.celery_client, "send_task", refuse)
    response = await client.post(
        "inference/generate",
        json={
            "model_id": payload["model_id"],
            "engine_id": payload["inference_engine_id"],
            "prompt": "hi",
        },
    )
    assert response.status_code == 503
