"""What happens between saving a run and a worker picking it up."""

import uuid

import pytest
from httpx import ASGITransport, AsyncClient

from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.enums import EngineType
from app.models.tables import (
    BenchmarkJob,
    BenchmarkResult,
    InferenceEngine,
    ModelEntry,
    QuantizationComparison,
    QuantizationResult,
)
from app.services import dispatch

WORKLOAD = {"input_tokens": 8, "output_tokens": 8}
RUNS = [
    ("benchmarks", {}, "benchmarks.run"),
    ("load-tests", {"concurrency_levels": [1, 2]}, "load_tests.run"),
    ("quantization-comparisons", {"quantization_methods": ["fp32"]}, "quantization.run"),
]


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.fixture
async def target() -> dict[str, str]:
    async with AsyncSessionLocal() as db:
        model = ModelEntry(name=f"dispatch-{uuid.uuid4()}", provider="test")
        engine = InferenceEngine(
            name=f"dispatch-{uuid.uuid4()}", engine_type=EngineType.TRANSFORMERS, model_path="x"
        )
        db.add_all([model, engine])
        await db.commit()
        return {"model_id": str(model.id), "inference_engine_id": str(engine.id)}


@pytest.mark.parametrize(("path", "extra", "task"), RUNS)
async def test_a_run_is_queued_before_the_worker_hears_of_it(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch, path, extra, task
) -> None:
    """A fast worker may start at once. Setting "queued" after the dispatch
    would overwrite its status and leave the run queued forever."""
    sent: list[tuple] = []
    monkeypatch.setattr(
        dispatch.celery_client,
        "send_task",
        lambda name, args, task_id, ignore_result: sent.append((name, args, task_id)),
    )

    response = await client.post(f"/api/v1/{path}", json={**target, **WORKLOAD, **extra})

    assert response.status_code == 201
    run = response.json()["data"]
    assert run["status"] == "queued"
    assert sent == [(task, [run["id"]], run["id"])]


@pytest.mark.parametrize(("path", "extra", "task"), RUNS)
async def test_a_run_fails_visibly_when_the_queue_is_down(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch, path, extra, task
) -> None:
    def refuse(*_args: object, **_options: object) -> None:
        raise ConnectionError("redis://user:secret@host")

    monkeypatch.setattr(dispatch.celery_client, "send_task", refuse)

    response = await client.post(f"/api/v1/{path}", json={**target, **WORKLOAD, **extra})

    assert response.status_code == 503
    assert response.json()["error"] == dispatch.QUEUE_UNAVAILABLE
    runs = (await client.get(f"/api/v1/{path}?limit=200")).json()["data"]
    [run] = [r for r in runs if r["model_id"] == target["model_id"]]
    assert (run["status"], run["error_message"]) == ("failed", dispatch.QUEUE_UNAVAILABLE)


@pytest.mark.parametrize(("path", "extra", "task"), RUNS)
async def test_an_unknown_prompt_dataset_is_refused(
    client: AsyncClient, target: dict, path, extra, task
) -> None:
    payload = {**target, **WORKLOAD, **extra, "prompt_dataset": "made-up"}
    assert (await client.post(f"/api/v1/{path}", json=payload)).status_code == 422


async def test_a_method_without_a_successful_request_has_no_timings(
    client: AsyncClient, target: dict
) -> None:
    ids = {key: uuid.UUID(value) for key, value in target.items()}
    async with AsyncSessionLocal() as db:
        comparison = QuantizationComparison(
            **ids,
            **WORKLOAD,
            quantization_methods=["fp32", "bf16"],
            baseline_quantization="fp32",
            max_output_tokens=8,
        )
        db.add(comparison)
        await db.flush()
        for method, successes in (("fp32", 2), ("bf16", 0)):
            job = BenchmarkJob(
                **ids, **WORKLOAD, quantization=method, quantization_comparison_id=comparison.id
            )
            db.add(job)
            await db.flush()
            db.add_all(
                [
                    BenchmarkResult(
                        job_id=job.id,
                        total_requests=2,
                        successful_requests=successes,
                        latency_p95_ms=100.0 if successes else 0.0,
                    ),
                    QuantizationResult(job_id=job.id, quantization_method=method),
                ]
            )
        await db.commit()
        comparison_id = comparison.id

    response = await client.get(f"/api/v1/quantization-comparisons/{comparison_id}/results")

    rows = {r["quantization"]: r for r in response.json()["data"]["comparison_table"]}
    assert rows["fp32"]["latency_p95_ms"] == 100.0
    assert rows["bf16"]["latency_p95_ms"] is None
    assert rows["bf16"]["pct_vs_baseline"]["latency_p95_ms"] is None
