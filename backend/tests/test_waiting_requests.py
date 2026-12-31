"""Requests that wait for something slow or broken: the worker, Hugging Face,
or Redis. None of them may block or break the others."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import insert

from app.core.exceptions import NotFoundError, UpstreamServiceError
from app.crud import crud
from app.db.session import AsyncSessionLocal, engine
from app.main import app
from app.models import BenchmarkJob, GpuDevice, InferenceEngine, ModelEntry
from app.models.enums import EngineType, JobStatus
from app.models.tables import GpuMonitoringSample
from app.services import dispatch, huggingface_client


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test/api/v1/"
    ) as http:
        yield http


@pytest.fixture
async def target() -> dict[str, str]:
    async with AsyncSessionLocal() as db:
        model = ModelEntry(name=f"waiting-{uuid.uuid4()}", provider="test")
        row = InferenceEngine(
            name=f"waiting-{uuid.uuid4()}", engine_type=EngineType.VLLM, endpoint_url="http://x"
        )
        db.add_all([model, row])
        await db.commit()
        return {"model_id": str(model.id), "engine_id": str(row.id)}


async def test_waiting_for_a_worker_holds_no_database_connection(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pool has ten connections, so ten people waiting for a slow model
    would otherwise stop the whole application."""
    in_use: list[int] = []
    sent: list[dict] = []

    class Pending:
        def get(self, timeout: int) -> dict:
            in_use.append(engine.pool.checkedout())  # type: ignore[attr-defined]
            return {"healthy": True}

    def send_task(name: str, **options: object) -> Pending:
        sent.append(options)
        return Pending()

    monkeypatch.setattr(dispatch.celery_client, "send_task", send_task)
    response = await client.get(f"engines/{target['engine_id']}/health")

    assert response.json()["data"]["healthy"] is True
    assert in_use == [0]
    # An abandoned request must not keep a worker busy later.
    assert sent[0]["expires"] > 0


async def test_a_health_check_without_a_queue_says_so(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise ConnectionError("redis://user:secret@host")

    monkeypatch.setattr(dispatch.celery_client, "send_task", refuse)
    response = await client.get(f"engines/{target['engine_id']}/health")

    assert response.status_code == 503
    assert "queue" in response.json()["error"]
    assert "secret" not in response.text


async def test_a_run_that_reached_the_worker_after_all_is_not_failed(target: dict) -> None:
    """The connection can break after Redis already has the message."""
    async with AsyncSessionLocal() as db:
        job = BenchmarkJob(
            model_id=uuid.UUID(target["model_id"]),
            inference_engine_id=uuid.UUID(target["engine_id"]),
            status=JobStatus.COMPLETED,
            input_tokens=1,
            output_tokens=1,
        )
        db.add(job)
        await db.commit()
        await crud.fail_queued_run(db, job, "not sent")
        await db.refresh(job)
        assert (job.status, job.error_message) == (JobStatus.COMPLETED, None)


async def test_cancelling_works_while_redis_is_down(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dispatch.celery_client, "send_task", lambda *a, **k: None)
    monkeypatch.setattr(dispatch.celery_client.conf, "broker_url", "redis://127.0.0.1:1/0")
    created = await client.post(
        "benchmarks",
        json={
            "model_id": target["model_id"],
            "inference_engine_id": target["engine_id"],
            "input_tokens": 1,
            "output_tokens": 1,
        },
    )
    started = asyncio.get_running_loop().time()
    response = await client.post(f"benchmarks/{created.json()['data']['id']}/cancel")

    assert response.json()["data"]["status"] == "cancelled"
    assert asyncio.get_running_loop().time() - started < 2


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch):
    """Answers every Hugging Face request with the given response, uncached."""

    def answer(response: httpx.Response | Exception) -> None:
        def handle(_: httpx.Request) -> httpx.Response:
            if isinstance(response, Exception):
                raise response
            return response

        real = httpx.AsyncClient
        monkeypatch.setattr(
            huggingface_client.httpx,
            "AsyncClient",
            lambda **options: real(transport=httpx.MockTransport(handle), **options),
        )

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(huggingface_client.asyncio, "sleep", no_wait)
    return answer


@pytest.mark.parametrize(
    ("response", "status"),
    [
        (httpx.Response(400, text="secret"), 502),
        (httpx.Response(500, text="secret"), 502),
        (httpx.Response(200, text="<html>secret"), 502),
        (httpx.ConnectError("secret"), 502),
        (httpx.Response(429), 429),
    ],
)
async def test_a_broken_hub_is_reported_without_its_details(hub, response, status) -> None:
    hub(response)
    with pytest.raises(UpstreamServiceError) as error:
        await huggingface_client.get_model_detail(f"a/{uuid.uuid4()}")
    assert error.value.status_code == status
    assert "secret" not in error.value.message


async def test_a_missing_model_is_not_found(hub) -> None:
    hub(httpx.Response(404))
    with pytest.raises(NotFoundError):
        await huggingface_client.get_model_detail(f"a/{uuid.uuid4()}")


async def test_model_search_works_without_its_cache(hub, monkeypatch: pytest.MonkeyPatch) -> None:
    class Down:
        async def get(self, *_: object) -> None:
            raise RedisConnectionError("down")

        async def set(self, *_: object, **__: object) -> None:
            raise RedisConnectionError("down")

    monkeypatch.setattr(huggingface_client, "redis_client", Down())
    hub(httpx.Response(200, content=json.dumps([{"id": "a/b-7B"}])))

    result = await huggingface_client.search_models("x", None, None, None, None, 5, 0)

    assert [m.hf_model_id for m in result.items] == ["a/b-7B"]


@pytest.mark.parametrize("count", [0, 1, 500, 501, 2400])
async def test_a_long_history_covers_the_whole_time_range(count: int) -> None:
    """A day has far more samples than a chart can show. The first 500 of them
    would show the morning as if it were the whole day."""
    now = datetime.now(UTC).replace(microsecond=0)
    async with AsyncSessionLocal() as db:
        device = GpuDevice(name=f"gpu-{uuid.uuid4()}", device_index=0, vendor="NVIDIA")
        db.add(device)
        await db.commit()
        times = [now - timedelta(seconds=10 * i) for i in range(count)]
        if times:
            await db.execute(
                insert(GpuMonitoringSample),
                [{"gpu_device_id": device.id, "recorded_at": t} for t in times],
            )
            await db.commit()

        history = await crud.get_gpu_history(db, device.id, now - timedelta(days=1))

        shown = [s.recorded_at for s in history]
        assert shown == sorted(shown)
        assert len(shown) == count if count <= 500 else 250 <= len(shown) <= 500
        if times:
            assert shown[-1] == times[0]
            assert shown[0] - times[-1] < timedelta(seconds=60)
        await db.delete(device)
        await db.commit()
