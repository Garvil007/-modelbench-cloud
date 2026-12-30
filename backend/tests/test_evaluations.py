import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select

from app.api.v1 import evaluations as evaluations_api
from app.db.session import AsyncSessionLocal
from app.main import app
from app.models import (
    EngineType,
    EvaluationDataset,
    EvaluationExample,
    EvaluationResponse,
    EvaluationRun,
    InferenceEngine,
    JobStatus,
    ModelEntry,
)

PREFIX = "pytest-eval-"
JSONL = "\n".join(
    [
        '{"prompt": "Capital of France?", "expected_output": "Paris"}',
        '{"prompt": "2+2?", "expected_output": "4"}',
        '{"prompt": "Explain rain", "reference_answer": "Water falls", "metadata": {"topic": "w"}}',
    ]
)


@pytest.fixture(autouse=True)
async def remove_test_rows() -> AsyncIterator[None]:
    yield
    async with AsyncSessionLocal() as db:
        # Models first: deleting one cascades to its runs, freeing the rest.
        for table in (ModelEntry, InferenceEngine, EvaluationDataset):
            await db.execute(delete(table).where(table.name.startswith(PREFIX)))
        await db.commit()


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Records dispatches so no live worker picks up these test runs."""
    calls: list[tuple] = []
    monkeypatch.setattr(
        evaluations_api.celery_client,
        "send_task",
        lambda name, args, ignore_result: calls.append((name, args)),
    )
    return calls


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.fixture
async def target() -> dict:
    async with AsyncSessionLocal() as db:
        model = ModelEntry(name=f"{PREFIX}{uuid.uuid4()}", provider="test")
        engine = InferenceEngine(
            name=f"{PREFIX}{uuid.uuid4()}",
            engine_type=EngineType.VLLM,
            endpoint_url="http://127.0.0.1:9",
        )
        db.add_all([model, engine])
        await db.commit()
        return {"model_id": str(model.id), "inference_engine_id": str(engine.id)}


async def create_dataset(client: AsyncClient, jsonl: str = JSONL) -> dict:
    response = await client.post(
        "/api/v1/evaluation-datasets", json={"name": f"{PREFIX}{uuid.uuid4()}", "jsonl": jsonl}
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def complete_run(run_id: str, answers: list[str], outcomes: list[str]) -> None:
    """Stands in for the worker, which has its own tests."""
    async with AsyncSessionLocal() as db:
        run = await db.get(EvaluationRun, uuid.UUID(run_id))
        assert run is not None
        examples = (
            await db.scalars(
                select(EvaluationExample)
                .where(EvaluationExample.dataset_id == run.dataset_id)
                .order_by(EvaluationExample.position)
            )
        ).all()
        for example, answer, outcome in zip(examples, answers, outcomes, strict=True):
            db.add(
                EvaluationResponse(
                    run_id=run.id,
                    example_id=example.id,
                    position=example.position,
                    response_text=answer,
                    extra_samples=[],
                    latency_ms=10.0,
                    outcome=outcome,
                    failure_reasons=["exact_match_failed"] if outcome == "failed" else [],
                    metrics={"rouge_l": 0.5},
                )
            )
        run.status = JobStatus.COMPLETED
        await db.commit()


async def test_dataset_lifecycle(client: AsyncClient) -> None:
    dataset = await create_dataset(client)
    url = f"/api/v1/evaluation-datasets/{dataset['id']}"

    assert dataset["example_count"] == 3
    assert dataset["expected_output_count"] == 2
    assert dataset["reference_answer_count"] == 1
    assert len(dataset["content_sha256"]) == 64

    page = (await client.get(f"{url}/examples?skip=2&limit=5")).json()["data"]
    assert page["total"] == 3
    assert page["items"][0]["prompt"] == "Explain rain"
    assert page["items"][0]["metadata"] == {"topic": "w"}

    duplicate = await client.post(
        "/api/v1/evaluation-datasets", json={"name": dataset["name"], "jsonl": JSONL}
    )
    assert duplicate.status_code == 409

    assert (await client.delete(url)).status_code == 200
    assert (await client.get(url)).status_code == 404


async def test_bad_dataset_reports_the_line(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/evaluation-datasets",
        json={"name": f"bad-{uuid.uuid4()}", "jsonl": '{"prompt": "a"}\n{"promt": "b"}'},
    )
    assert response.status_code == 422
    assert response.json()["error"].startswith("Line 2: unknown field(s) promt")


async def test_create_run_defaults_are_reproducible_and_dispatches(
    client: AsyncClient, target: dict, dispatched: list[tuple]
) -> None:
    dataset = await create_dataset(client)

    response = await client.post(
        "/api/v1/evaluations", json={**target, "dataset_id": dataset["id"]}
    )

    assert response.status_code == 201
    run = response.json()["data"]
    assert (run["temperature"], run["seed"], run["status"]) == (0.0, 42, "queued")
    assert run["total_examples"] == 3
    assert dispatched == [("evaluations.run", [run["id"]])]

    listed = await client.get(f"/api/v1/evaluations?dataset_id={dataset['id']}")
    assert [r["id"] for r in listed.json()["data"]] == [run["id"]]

    in_use = await client.delete(f"/api/v1/evaluation-datasets/{dataset['id']}")
    assert in_use.status_code == 409

    url = f"/api/v1/evaluations/{run['id']}"
    assert (await client.post(f"{url}/cancel")).json()["data"]["status"] == "cancelled"
    assert (await client.post(f"{url}/cancel")).status_code == 409


async def test_run_is_marked_failed_when_the_queue_is_down(
    client: AsyncClient, target: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise ConnectionError("redis down")

    monkeypatch.setattr(evaluations_api.celery_client, "send_task", refuse)
    dataset = await create_dataset(client)

    response = await client.post(
        "/api/v1/evaluations", json={**target, "dataset_id": dataset["id"]}
    )

    assert response.status_code == 503
    runs = await client.get(f"/api/v1/evaluations?dataset_id={dataset['id']}")
    assert runs.json()["data"][0]["status"] == "failed"


async def test_create_run_rejects_bad_configuration(
    client: AsyncClient, target: dict, dispatched: list[tuple]
) -> None:
    dataset = await create_dataset(client)
    base = {**target, "dataset_id": dataset["id"]}

    unsupported = await client.post("/api/v1/evaluations", json={**base, "quantization": "int4"})
    missing = await client.post("/api/v1/evaluations", json={**base, "model_id": str(uuid.uuid4())})
    too_many = await client.post("/api/v1/evaluations", json={**base, "consistency_samples": 99})

    assert unsupported.status_code == 422
    assert missing.status_code == 404
    assert too_many.status_code == 422
    assert dispatched == []


async def test_comparison_against_baseline(
    client: AsyncClient, target: dict, dispatched: list[tuple]
) -> None:
    dataset = await create_dataset(client)
    body = {**target, "dataset_id": dataset["id"]}
    baseline = (await client.post("/api/v1/evaluations", json=body)).json()["data"]

    early = await client.post(
        "/api/v1/evaluations", json={**body, "baseline_run_id": baseline["id"]}
    )
    assert early.status_code == 422  # baseline not completed yet

    await complete_run(
        baseline["id"], ["Paris", "5", "Water falls"], ["passed", "failed", "unscored"]
    )
    run = (
        await client.post("/api/v1/evaluations", json={**body, "baseline_run_id": baseline["id"]})
    ).json()["data"]
    await complete_run(run["id"], ["Lyon", "4", "Water falls"], ["failed", "passed", "unscored"])
    url = f"/api/v1/evaluations/{run['id']}"

    comparison = (await client.get(f"{url}/comparison")).json()["data"]
    assert comparison["baseline"]["id"] == baseline["id"]
    assert (comparison["regressed"], comparison["fixed"]) == (1, 1)
    assert comparison["identical_responses"] == 1
    assert comparison["verdict"] == "no_clear_change"

    prompts = {}
    for change in ("all", "changed", "regressed", "fixed"):
        page = (await client.get(f"{url}/comparison/examples?change={change}")).json()["data"]
        prompts[change] = [item["example"]["prompt"] for item in page["items"]]
        assert page["total"] == len(page["items"])
    assert prompts["all"] == ["Capital of France?", "2+2?", "Explain rain"]
    assert prompts["changed"] == ["Capital of France?", "2+2?"]
    assert prompts["regressed"] == ["Capital of France?"]
    assert prompts["fixed"] == ["2+2?"]

    failed = (await client.get(f"{url}/responses?outcome=failed&outcome=error")).json()["data"]
    assert failed["total"] == 1
    assert failed["items"][0]["response"]["response_text"] == "Lyon"


async def test_comparison_requires_a_completed_run_on_the_same_dataset(
    client: AsyncClient, target: dict, dispatched: list[tuple]
) -> None:
    runs = []
    for _ in range(2):
        dataset = await create_dataset(client)
        created = await client.post(
            "/api/v1/evaluations", json={**target, "dataset_id": dataset["id"]}
        )
        runs.append(created.json()["data"]["id"])
        await complete_run(runs[-1], ["a", "b", "c"], ["failed", "failed", "unscored"])
    url = f"/api/v1/evaluations/{runs[0]}/comparison"

    assert (await client.get(url)).status_code == 422
    assert (await client.get(f"{url}?baseline_run_id={runs[0]}")).status_code == 422
    other = await client.get(f"{url}?baseline_run_id={runs[1]}")
    assert other.status_code == 422
    assert "different dataset" in other.json()["error"]
