import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app.crud import analytics
from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.enums import EngineType, JobStatus
from app.models.evaluation_tables import EvaluationDataset, EvaluationRun
from app.models.tables import (
    BenchmarkJob,
    BenchmarkResult,
    GpuDevice,
    InferenceEngine,
    ModelEntry,
    QuantizationResult,
)

NOW = datetime.now(UTC)


class Seed:
    """Rows for one test, tied to a model, engines, a GPU and a dataset of its own."""

    def __init__(self) -> None:
        tag = uuid.uuid4().hex[:8]
        self.model = ModelEntry(id=uuid.uuid4(), name=f"analytics-{tag}", provider="test")
        self.local = InferenceEngine(
            id=uuid.uuid4(), name=f"local-{tag}", engine_type=EngineType.TRANSFORMERS
        )
        self.remote = InferenceEngine(
            id=uuid.uuid4(), name=f"remote-{tag}", engine_type=EngineType.VLLM
        )
        self.gpu = GpuDevice(id=uuid.uuid4(), name=f"gpu-{tag}", vendor="nvidia")
        self.dataset = EvaluationDataset(
            id=uuid.uuid4(),
            name=f"dataset-{tag}",
            content_sha256="0" * 64,
            example_count=4,
            expected_output_count=4,
            reference_answer_count=0,
            structured_count=0,
        )

    def job(self, engine: InferenceEngine | None = None, **overrides: object) -> BenchmarkJob:
        defaults: dict = {
            "id": uuid.uuid4(),
            "model_id": self.model.id,
            "inference_engine_id": (engine or self.local).id,
            "input_tokens": 64,
            "output_tokens": 32,
            "max_output_tokens": 32,
            "status": JobStatus.COMPLETED,
            "created_at": NOW,
        }
        return BenchmarkJob(**{**defaults, **overrides})

    def evaluation(self, passed: int, failed: int, age: timedelta) -> EvaluationRun:
        return EvaluationRun(
            model_id=self.model.id,
            inference_engine_id=self.local.id,
            dataset_id=self.dataset.id,
            quantization="INT8",
            temperature=0,
            top_p=1,
            max_output_tokens=32,
            seed=1,
            consistency_samples=1,
            semantic_enabled=False,
            status=JobStatus.COMPLETED,
            total_examples=4,
            summary={"outcomes": {"passed": passed, "failed": failed, "unscored": 0}},
            created_at=NOW - age,
        )


def result(
    job: BenchmarkJob, gpu_memory_mb: float | None = None, **overrides: object
) -> BenchmarkResult:
    defaults: dict = {
        "job_id": job.id,
        "total_requests": 10,
        "successful_requests": 10,
        "total_tokens_generated": 210,
        "throughput_tokens_per_sec": 50.0,
        "latency_avg_ms": 1100.0,
        "latency_p95_ms": 1500.0,
        "ttft_avg_ms": 100.0,
        "ttft_p95_ms": 120.0,
        "hardware_metadata": {
            "cpu_count": 8,
            "resource_usage": {"memory_mb": 900.0, "gpu_memory_mb": gpu_memory_mb},
        },
    }
    return BenchmarkResult(**{**defaults, **overrides})


@pytest.fixture
async def seed() -> AsyncIterator[Seed]:
    data = Seed()
    async with AsyncSessionLocal() as db:
        db.add_all([data.model, data.local, data.remote, data.gpu, data.dataset])
        await db.commit()
    yield data
    async with AsyncSessionLocal() as db:
        await db.execute(delete(ModelEntry).where(ModelEntry.id == data.model.id))
        await db.execute(delete(EvaluationDataset).where(EvaluationDataset.id == data.dataset.id))
        await db.execute(delete(GpuDevice).where(GpuDevice.id == data.gpu.id))
        await db.execute(
            delete(InferenceEngine).where(InferenceEngine.id.in_([data.local.id, data.remote.id]))
        )
        await db.commit()


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def save(*rows: object) -> None:
    async with AsyncSessionLocal() as db:
        for row in rows:
            db.add(row)
            await db.flush()
        await db.commit()


def with_gpu(job: BenchmarkJob, name: str | None, summary: dict | None) -> BenchmarkResult:
    usage = {"memory_mb": 900.0, "gpu_memory_mb": 3000.0, "gpu_name": name}
    return result(job, hardware_metadata={"resource_usage": usage, "gpu_summary": summary})


GPU_SUMMARY = {
    "device_name": "sampled",
    "peak_memory_mb": 9000.0,
    "peak_memory_percent": 90.0,
    "avg_utilization_percent": 60.0,
}


async def fetch(client: AsyncClient, seed: Seed, query: str = "") -> dict[str, dict]:
    response = await client.get(f"/api/v1/analytics/runs?limit=1000{query}")
    assert response.status_code == 200, response.text
    runs = response.json()["data"]["runs"]
    return {run["id"]: run for run in runs if run["model_id"] == str(seed.model.id)}


async def test_lists_only_completed_runs_inside_the_window(client: AsyncClient, seed: Seed) -> None:
    recent = seed.job()
    old = seed.job(created_at=NOW - timedelta(days=60))
    unfinished = seed.job(status=JobStatus.RUNNING)
    await save(recent, result(recent), old, result(old), unfinished)

    assert set(await fetch(client, seed)) == {str(recent.id), str(old.id)}
    assert set(await fetch(client, seed, "&days=30")) == {str(recent.id)}


async def test_run_metrics_are_normalized(client: AsyncClient, seed: Seed) -> None:
    job = seed.job(quantization=" INT8 ")
    await save(job, result(job))

    run = (await fetch(client, seed))[str(job.id)]

    assert run["time_per_output_token_ms"] == pytest.approx(50.0)
    assert run["quantization"] == "int8"
    assert run["workload"] == "general, 64 in / 32 out tokens"
    assert run["process_memory_mb"] == 900
    assert run["hardware"] == "CPU, 8 cores"


async def test_failed_timings_are_null_not_zero(client: AsyncClient, seed: Seed) -> None:
    job = seed.job()
    zeros = dict.fromkeys(
        ["throughput_tokens_per_sec", "latency_avg_ms", "latency_p95_ms", "ttft_avg_ms"], 0.0
    )
    failed = {"successful_requests": 0, "failed_requests": 10, "error_rate": 1.0}
    await save(job, result(job, total_tokens_generated=0, **zeros, **failed))

    run = (await fetch(client, seed))[str(job.id)]

    assert run["latency_p95_ms"] is None
    assert run["throughput_tokens_per_sec"] is None
    assert run["ttft_p95_ms"] is None
    assert run["error_rate"] == 1.0


async def test_gpu_summary_is_used_and_server_hardware_stays_unknown(
    client: AsyncClient, seed: Seed
) -> None:
    job = seed.job(seed.remote)
    await save(job, with_gpu(job, None, GPU_SUMMARY))

    run = (await fetch(client, seed))[str(job.id)]

    assert (run["gpu_memory_mb"], run["gpu_memory_percent"]) == (9000, 90)
    assert run["gpu_utilization_percent"] == 60
    assert run["gpu_memory_source"] == "device_samples"
    assert run["hardware"] == "Not recorded"
    assert run["process_memory_mb"] is None


async def test_server_without_a_summary_has_no_gpu_reading(client: AsyncClient, seed: Seed) -> None:
    job = seed.job(seed.remote)
    await save(job, with_gpu(job, None, None))
    assert (await fetch(client, seed))[str(job.id)]["gpu_memory_mb"] is None


async def test_hardware_label_does_not_depend_on_monitoring(
    client: AsyncClient, seed: Seed
) -> None:
    short, long = seed.job(), seed.job()
    await save(short, with_gpu(short, "RTX", None), long, with_gpu(long, "RTX", GPU_SUMMARY))

    runs = await fetch(client, seed)

    assert {run["hardware"] for run in runs.values()} == {"RTX"}
    assert runs[str(short.id)]["gpu_memory_source"] == "process_allocated"


async def test_shared_model_names_get_the_provider_even_if_only_one_has_runs(
    client: AsyncClient, seed: Seed
) -> None:
    twin = ModelEntry(id=uuid.uuid4(), name=seed.model.name, provider="other")
    job = seed.job()
    await save(twin, job, result(job))
    try:
        run = (await fetch(client, seed))[str(job.id)]
        assert run["model"] == f"{seed.model.name} (test)"
    finally:
        async with AsyncSessionLocal() as db:
            await db.execute(delete(ModelEntry).where(ModelEntry.id == twin.id))
            await db.commit()


async def test_quality_joins_quick_check_and_latest_evaluation(
    client: AsyncClient, seed: Seed
) -> None:
    job = seed.job(quantization="int8")
    other = seed.job(quantization="fp16")
    quick = QuantizationResult(
        job_id=job.id,
        quantization_method="int8",
        quality_score=0.5,
        quality_details={"per_prompt": [{"answer": "4"}, {"answer": "blue"}]},
        peak_gpu_memory_mb=2500,
    )
    await save(
        job,
        result(job),
        quick,
        other,
        result(other),
        seed.evaluation(0, 4, timedelta(days=2)),
        seed.evaluation(3, 1, timedelta(days=1)),
    )

    runs = await fetch(client, seed)

    scores = {q["source_label"]: (q["score"], q["examples"]) for q in runs[str(job.id)]["quality"]}
    assert scores == {"Quantization quick check": (0.5, 2), seed.dataset.name: (0.75, 4)}
    assert runs[str(job.id)]["gpu_memory_source"] == "process_peak"
    assert runs[str(other.id)]["quality"] == []


async def test_compare_returns_groups_warnings_and_insights(
    client: AsyncClient, seed: Seed
) -> None:
    fast = seed.job()
    slow = seed.job(seed.remote, concurrency=8)
    await save(fast, result(fast), slow, result(slow, ttft_p95_ms=4000.0))

    response = await client.post(
        "/api/v1/analytics/compare",
        json={"run_ids": [str(fast.id), str(slow.id)], "group_by": "engine"},
    )

    data = response.json()["data"]
    assert {group["key"] for group in data["groups"]} == {seed.local.name, seed.remote.name}
    assert "concurrency" in data["warnings"][0]
    [insight] = data["insights"]
    assert (insight["rule"], insight["run_ids"]) == ("high_ttft", [str(slow.id)])


async def test_compare_rejects_unknown_runs_and_bad_input(client: AsyncClient) -> None:
    url = "/api/v1/analytics/compare"
    unknown = await client.post(url, json={"run_ids": [str(uuid.uuid4())]})
    empty = await client.post(url, json={"run_ids": []})
    bad_group = await client.post(
        url, json={"run_ids": [str(uuid.uuid4())], "group_by": "raw_samples"}
    )
    assert (unknown.status_code, empty.status_code, bad_group.status_code) == (404, 422, 422)


def test_the_label_uses_what_the_server_reported() -> None:
    def label(options: dict, proof: dict | None) -> str:
        settings = {
            "enabled": True,
            "method": "eagle3",
            "draft_model": "org/draft",
            "num_speculative_tokens": 3,
            "engine_options": options,
        }
        job = SimpleNamespace(
            speculative_decoding=settings,
            result=SimpleNamespace(hardware_metadata={"speculative_decoding": proof}),
        )
        return analytics._decoding(job)

    line = {"engine_options": {"eagle_topk": 1, "num_steps": 3}}
    tree = {"engine_options": {"eagle_topk": 4, "num_steps": 3}}
    assert label({}, line) == label({"eagle_topk": 1}, line) == "eagle3, org/draft, 3 tokens"
    assert label({}, tree) == "eagle3, org/draft, 3 tokens, eagle_topk 4"
    assert label({}, None).endswith("not confirmed by the worker")
    lossy = line | {"undeclared": ["rejection_sample_method"]}
    assert label({}, lossy) == "eagle3, org/draft, 3 tokens, lossy acceptance"
