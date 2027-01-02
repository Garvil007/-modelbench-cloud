"""Generates reports through the API and checks every export against the
measurements stored in the database."""

import csv
import io
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from pypdf import PdfReader
from sqlalchemy import delete

from app.db.session import AsyncSessionLocal
from app.main import app
from app.models.enums import EngineType, JobStatus
from app.models.tables import (
    BenchmarkConfiguration,
    BenchmarkJob,
    BenchmarkResult,
    InferenceEngine,
    ModelEntry,
    QuantizationComparison,
    QuantizationResult,
)
from app.services.report_builder import METRICS

SECRETS = {"api_key": "sk-report-secret", "endpoint_url": "http://user:hunter2@gpu.internal:8001"}
REQUESTS = [
    {
        "request": number,
        "success": number != 3,
        "ttft_ms": None if number == 3 else 100.0 + number,
        "latency_ms": 1000.0 + number,
        "queue_wait_ms": 0.5,
        "input_tokens": 64,
        "output_tokens": None if number == 3 else 21,
        "error_type": "=EngineConnectionError" if number == 3 else None,
    }
    for number in range(1, 5)
]


class Seed:
    def __init__(self) -> None:
        tag = uuid.uuid4().hex[:8]
        self.tag = tag
        self.model = ModelEntry(
            id=uuid.uuid4(), name=f"report <b>&{tag}", provider="test", parameters_billion=7
        )
        self.local = InferenceEngine(
            id=uuid.uuid4(), name=f"local-{tag}", engine_type=EngineType.TRANSFORMERS
        )
        self.remote = InferenceEngine(
            id=uuid.uuid4(), name=f"remote-{tag}", engine_type=EngineType.VLLM, **SECRETS
        )
        self.mock = InferenceEngine(
            id=uuid.uuid4(), name=f"mock-{tag}", engine_type=EngineType.VLLM, is_demo=True
        )

    @property
    def engines(self) -> list[InferenceEngine]:
        return [self.local, self.remote, self.mock]

    def job(self, engine: InferenceEngine | None = None, **overrides: object) -> BenchmarkJob:
        defaults: dict = {
            "id": uuid.uuid4(),
            "model_id": self.model.id,
            "inference_engine_id": (engine or self.local).id,
            "input_tokens": 64,
            "output_tokens": 32,
            "max_output_tokens": 32,
            "num_requests": 4,
            "concurrency": 2,
            "status": JobStatus.COMPLETED,
            "started_at": datetime(2026, 12, 28, 9, 0, 0, tzinfo=UTC),
            "completed_at": datetime(2026, 12, 28, 9, 5, 7, tzinfo=UTC),
        }
        return BenchmarkJob(**{**defaults, **overrides})


def result(job: BenchmarkJob, **overrides: object) -> BenchmarkResult:
    defaults: dict = {
        "job_id": job.id,
        "total_requests": 4,
        "successful_requests": 3,
        "failed_requests": 1,
        "error_rate": 0.25,
        "total_tokens_generated": 63,
        "input_token_count": 192,
        "duration_seconds": 2.5,
        "throughput_tokens_per_sec": 25.2,
        "total_tokens_per_sec": 102.0,
        "requests_per_sec": 1.2,
        "latency_avg_ms": 1002.3,
        "latency_p50_ms": 1002.0,
        "latency_p90_ms": 1004.0,
        "latency_p95_ms": 1005.0,
        "latency_p99_ms": 1006.0,
        "ttft_avg_ms": 102.3,
        "ttft_p50_ms": 102.0,
        "ttft_p90_ms": 104.0,
        "ttft_p95_ms": 105.0,
        "ttft_p99_ms": 106.0,
        "hardware_metadata": {
            "platform": "TestOS",
            "cpu_count": 8,
            "resource_usage": {"gpu_memory_mb": 3072.0, "gpu_name": "Test GPU"},
        },
        "raw_samples": [1001.0, 1002.0, 1004.0],
        "raw_ttft_samples": [101.0, 102.0, 104.0],
        "request_samples": REQUESTS,
    }
    return BenchmarkResult(**{**defaults, **overrides})


@pytest.fixture
async def seed() -> AsyncIterator[Seed]:
    data = Seed()
    await save(data.model, *data.engines)
    yield data
    async with AsyncSessionLocal() as db:
        # Jobs, results and reports go with the model.
        await db.execute(delete(ModelEntry).where(ModelEntry.id == data.model.id))
        await db.execute(
            delete(InferenceEngine).where(InferenceEngine.id.in_([e.id for e in data.engines]))
        )
        await db.commit()


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def save(*rows: object) -> None:
    # Keep the ids readable after the commit.
    async with AsyncSessionLocal() as db:
        db.sync_session.expire_on_commit = False
        for row in rows:
            db.add(row)
            await db.flush()
        await db.commit()


async def create(client: AsyncClient, job: BenchmarkJob, **payload: object) -> dict:
    response = await client.post("/api/v1/reports", json={"job_id": str(job.id), **payload})
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def download(client: AsyncClient, report: dict, file_format: str) -> bytes:
    response = await client.get(f"/api/v1/reports/{report['id']}/download?format={file_format}")
    assert response.status_code == 200, response.text
    expected = f'attachment; filename="{report["file_name"]}.{file_format}"'
    assert response.headers["content-disposition"] == expected
    return response.content


async def download_json(client: AsyncClient, report: dict) -> dict:
    response = await client.get(f"/api/v1/reports/{report['id']}/download?format=json")
    return response.json()


def pdf_pages(body: bytes) -> list[str]:
    assert body.startswith(b"%PDF-")
    # Wrapped cells break lines, so compare with single spaces.
    return [" ".join(page.extract_text().split()) for page in PdfReader(io.BytesIO(body)).pages]


async def test_pdf_has_every_required_part(client: AsyncClient, seed: Seed) -> None:
    baseline = seed.job(concurrency=1)
    job = seed.job(quantization="INT8")
    await save(baseline, result(baseline, throughput_tokens_per_sec=20.0), job, result(job))
    report = await create(client, job, title="Weekly check", baseline_job_id=str(baseline.id))

    text = " ".join(pdf_pages(await download(client, report, "pdf")))

    for expected in (
        "Weekly check",
        str(job.id),
        "2026-12-28 09:05:07 UTC",
        seed.model.name,
        "7 billion",
        seed.local.name,
        "Transformers",
        "Test GPU",
        "INT8",
        "Prompt dataset general",
        "TTFT P95 105.0 ms",
        "Latency P50 1,002.0 ms",
        "Latency P90 1,004.0 ms",
        "Latency P95 1,005.0 ms",
        "Latency P99 1,006.0 ms",
        "Output throughput 25.20 tokens/s",
        "GPU memory 3,072.0 MB",
        "Quality evaluation",
        "Not measured",
        "Comparison with baseline",
        "+26.0%",
        "Key observations",
        "1 of 4 requests failed",
    ):
        assert expected in text, expected
    assert "DEMO" not in text


async def test_json_holds_the_stored_configuration_and_results(
    client: AsyncClient, seed: Seed
) -> None:
    job = seed.job()
    stored = result(job)
    await save(job, stored)

    document = await download_json(client, await create(client, job))

    assert document["data_source"] == "measured"
    assert document["requests"] == REQUESTS
    for name in ("num_requests", "concurrency", "input_tokens", "max_output_tokens", "temperature"):
        assert document["workload"][name] == getattr(job, name)
    recorded = [m.key for m in METRICS if hasattr(BenchmarkResult, m.key)]
    assert len(recorded) >= 20
    for key in recorded:
        assert document["results"][key] == getattr(stored, key), key
    assert document["results"]["gpu_utilization_percent"] is None


async def test_csv_holds_each_request_and_the_aggregates(client: AsyncClient, seed: Seed) -> None:
    job = seed.job()
    stored = result(job)
    await save(job, stored)

    body = await download(client, await create(client, job), "csv")
    rows = list(csv.DictReader(io.StringIO(body.decode(), newline="")))

    requests = [row for row in rows if row["record_type"] == "request"]
    assert [float(row["latency_ms"]) for row in requests] == [r["latency_ms"] for r in REQUESTS]
    assert [row["ttft_ms"] for row in requests] == ["101.0", "102.0", "", "104.0"]
    assert requests[2]["success"] == "False"
    assert requests[2]["error_type"].startswith("'=")
    aggregates = {row["metric"]: row["value"] for row in rows if row["record_type"] == "aggregate"}
    assert set(aggregates) == {metric.key for metric in METRICS}
    assert float(aggregates["latency_p99_ms"]) == stored.latency_p99_ms
    assert aggregates["gpu_utilization_percent"] == ""
    assert len(rows) == len(requests) + len(aggregates)
    assert {(row["benchmark_id"], row["data_source"]) for row in rows} == {
        (str(job.id), "measured")
    }


async def test_older_runs_export_unpaired_samples_with_a_warning(
    client: AsyncClient, seed: Seed
) -> None:
    job = seed.job()
    await save(job, result(job, request_samples=None))
    report = await create(client, job)

    rows = list(csv.DictReader(io.StringIO((await download(client, report, "csv")).decode())))

    assert not [row for row in rows if row["record_type"] == "request"]
    samples = [row for row in rows if row["record_type"] == "unpaired_sample"]
    assert [(s["metric"], s["value"]) for s in samples[::3]] == [
        ("latency_ms", "1001.0"),
        ("ttft_ms", "101.0"),
    ]
    assert any("predates per-request recording" in note for note in report["notes"])


@pytest.mark.parametrize("source", ["job", "engine"])
async def test_demo_data_is_labelled_everywhere(
    client: AsyncClient, seed: Seed, source: str
) -> None:
    job = seed.job(is_demo=True) if source == "job" else seed.job(seed.mock)
    await save(job, result(job))
    report = await create(client, job)

    assert report["is_demo"] is True
    assert report["file_name"].startswith("DEMO-")
    pages = pdf_pages(await download(client, report, "pdf"))
    assert len(pages) > 1
    assert all("DEMO DATA" in page for page in pages)
    assert "not real benchmark measurements" in pages[0]
    document = await download_json(client, report)
    assert document["data_source"] == "demo"
    assert "DEMO DATA" in document["notice"]
    rows = csv.DictReader(io.StringIO((await download(client, report, "csv")).decode()))
    assert {row["data_source"] for row in rows} == {"demo"}


@pytest.mark.parametrize("role", ["job", "baseline"])
async def test_marking_a_run_as_demo_later_labels_its_reports(
    client: AsyncClient, seed: Seed, role: str
) -> None:
    job, baseline = seed.job(), seed.job(seed.remote)
    await save(job, result(job), baseline, result(baseline))
    report = await create(client, job, baseline_job_id=str(baseline.id))
    assert report["is_demo"] is False

    async with AsyncSessionLocal() as db:
        engine = await db.get(InferenceEngine, (seed.local if role == "job" else seed.remote).id)
        assert engine is not None
        engine.is_demo = True
        await db.commit()

    url = f"/api/v1/reports?search={seed.tag}&is_demo="
    listed = (await client.get(f"{url}true")).json()["data"]["items"]
    assert [(item["id"], item["is_demo"]) for item in listed] == [(report["id"], True)]
    assert (await client.get(f"{url}false")).json()["data"]["total"] == 0
    assert (await download_json(client, report))["data_source"] == "demo"
    pdf = await client.get(f"/api/v1/reports/{report['id']}/download?format=pdf")
    assert all("DEMO DATA" in page for page in pdf_pages(pdf.content))


async def test_real_report_rejects_a_demo_baseline(client: AsyncClient, seed: Seed) -> None:
    job, demo = seed.job(), seed.job(is_demo=True)
    await save(job, result(job), demo, result(demo))

    payload = {"job_id": str(job.id), "baseline_job_id": str(demo.id)}
    response = await client.post("/api/v1/reports", json=payload)

    assert response.status_code == 422
    assert "Demo data" in response.json()["error"]


async def test_connection_details_are_never_exported(client: AsyncClient, seed: Seed) -> None:
    job = seed.job(seed.remote)
    await save(job, result(job))
    report = await create(client, job)

    exported = [
        str(report),
        (await download(client, report, "json")).decode(),
        (await download(client, report, "csv")).decode(),
        *pdf_pages(await download(client, report, "pdf")),
    ]
    for secret in ("sk-report-secret", "hunter2", "gpu.internal"):
        assert not any(secret in text for text in exported)


async def test_failed_run_reports_missing_timings_not_zero(client: AsyncClient, seed: Seed) -> None:
    job = seed.job()
    timings = [m.key for m in METRICS if m.key.startswith(("latency_", "ttft_"))]
    zeros = dict.fromkeys([*timings, "throughput_tokens_per_sec", "requests_per_sec"], 0.0)
    counts = {"successful_requests": 0, "failed_requests": 4, "error_rate": 1.0}
    await save(job, result(job, **zeros, **counts))

    report = await create(client, job)
    results = (await download_json(client, report))["results"]

    assert all(results[key] is None for key in zeros)
    assert results["error_rate"] == 1.0
    assert report["observations"][0]["title"] == "No request succeeded"


async def test_quantization_run_uses_its_comparison_baseline(
    client: AsyncClient, seed: Seed
) -> None:
    sweep = QuantizationComparison(
        id=uuid.uuid4(),
        model_id=seed.model.id,
        inference_engine_id=seed.local.id,
        quantization_methods=["fp32", "int8"],
        baseline_quantization="fp32",
        input_tokens=64,
        output_tokens=32,
        status=JobStatus.COMPLETED,
    )
    baseline = seed.job(quantization_comparison_id=sweep.id, quantization="fp32")
    job = seed.job(quantization_comparison_id=sweep.id, quantization="int8")
    details = [
        QuantizationResult(
            job_id=item.id,
            quantization_method=item.quantization,
            quality_score=score,
            quality_details={"per_prompt": [{}, {}]},
        )
        for item, score in ((baseline, 1.0), (job, 0.5))
    ]
    slow = result(baseline, latency_p95_ms=2010.0)
    await save(sweep, baseline, slow, job, result(job), *details)

    report = await create(client, job)
    own = await create(client, baseline)

    rows = {row["label"]: row for row in report["comparison"]}
    assert rows["Latency P95"]["change"] == "-50.0%"
    assert rows["Latency P95"]["verdict"] == "better"
    assert rows["Output throughput"]["verdict"] == "similar"
    assert rows["Quality: Quantization quick check"]["change"] == "-50.0 points"
    assert report["baseline_differences"] == ["quantization: INT8 here, FP32 in the baseline"]
    assert own["has_baseline"] is False
    document = await download_json(client, report)
    assert document["results"]["queue_wait_avg_ms"] is None
    assert {request["queue_wait_ms"] for request in document["requests"]} == {None}
    assert "is the baseline" in own["baseline_note"]


async def test_quality_check_with_failed_generations_is_not_reported_as_a_score(
    client: AsyncClient, seed: Seed
) -> None:
    job = seed.job(quantization="int8")
    details = QuantizationResult(
        job_id=job.id,
        quantization_method="int8",
        quality_score=0.0,
        quality_details={"per_prompt": [{"answer": "<error: out of memory>", "matched": False}]},
    )
    await save(job, result(job), details)

    document = await download_json(client, await create(client, job))

    assert document["quality"] == []


async def test_report_is_frozen_when_generated(client: AsyncClient, seed: Seed) -> None:
    job = seed.job()
    await save(job, result(job))
    report = await create(client, job)
    original_name = seed.model.name

    async with AsyncSessionLocal() as db:
        model = await db.get(ModelEntry, seed.model.id)
        assert model is not None
        model.name = f"renamed-{seed.tag}"
        await db.commit()

    reread = (await client.get(f"/api/v1/reports/{report['id']}")).json()["data"]
    assert reread["model"] == original_name
    assert reread == report


async def test_list_searches_filters_and_pages(client: AsyncClient, seed: Seed) -> None:
    real = seed.job(quantization="int8")
    demo = seed.job(seed.mock)
    await save(real, result(real), demo, result(demo))
    real_id = (await create(client, real, title=f"100% {seed.tag}"))["id"]
    demo_id = (await create(client, demo))["id"]

    async def ids(query: str) -> list[str]:
        response = await client.get(f"/api/v1/reports?{query}")
        assert response.status_code == 200, response.text
        return [item["id"] for item in response.json()["data"]["items"]]

    assert await ids(f"search={seed.tag}") == [demo_id, real_id]
    assert await ids(f"search={seed.tag}&limit=1&skip=1") == [real_id]
    assert await ids(f"search={seed.tag}&is_demo=false&days=1") == [real_id]
    assert await ids(f"search={seed.tag}&engine_type=vllm") == [demo_id]
    assert await ids(f"search={seed.tag}&quantization=INT8") == [real_id]
    assert await ids(f"search={real.id}") == [real_id]
    assert await ids(f"search=100%25%20{seed.tag}") == [real_id]
    assert await ids(f"search=1%25{seed.tag}") == []


async def test_rejects_jobs_without_a_result_and_bad_input(client: AsyncClient, seed: Seed) -> None:
    running, job = seed.job(status=JobStatus.RUNNING), seed.job()
    await save(running, job, result(job))

    async def status(**payload: str) -> int:
        return (await client.post("/api/v1/reports", json=payload)).status_code

    assert await status(job_id=str(running.id)) == 409
    assert await status(job_id=str(uuid.uuid4())) == 404
    assert await status(job_id=str(job.id), baseline_job_id=str(job.id)) == 422
    assert await status(job_id=str(job.id), title="  ") == 422
    report = await create(client, job)
    url = f"/api/v1/reports/{report['id']}/download"
    assert (await client.get(f"{url}?format=exe")).status_code == 422
    assert (await client.get(f"/api/v1/reports/{uuid.uuid4()}")).status_code == 404


async def test_remote_run_does_not_report_the_worker_gpu(client: AsyncClient, seed: Seed) -> None:
    remote, local = seed.job(seed.remote), seed.job()
    await save(remote, result(remote), local, result(local))

    remote_document = await download_json(client, await create(client, remote))
    local_document = await download_json(client, await create(client, local))

    assert remote_document["hardware"]["gpu_name"] is None
    assert local_document["hardware"]["gpu_name"] == "Test GPU"


async def test_short_run_explains_its_high_percentiles(client: AsyncClient, seed: Seed) -> None:
    job = seed.job()
    await save(job, result(job))

    notes = (await create(client, job))["notes"]

    expected = "Only 3 requests succeeded, so P90, P95 and P99 are simply the slowest request."
    assert expected in notes


@pytest.mark.parametrize(
    ("proof", "expected"),
    [
        (
            {"verified": ["num_speculative_tokens"], "unconfirmed": ["draft_model"]},
            "Only stated by the user: draft model.",
        ),
        (
            {"draft_revision": "v2", "undeclared": ["draft_revision"]},
            "not stated by the user: draft revision.",
        ),
        (None, "may have been a standard run"),
    ],
)
async def test_a_report_says_what_is_known_about_speculative_decoding(
    client: AsyncClient, seed: Seed, proof: dict | None, expected: str
) -> None:
    settings = {"method": "eagle3", "draft_model": "org/draft", "num_speculative_tokens": 3}
    settings |= {"engine_options": {"eagle_topk": 4}, "draft_revision": "v2"}
    job = seed.job(
        configuration=BenchmarkConfiguration(
            name="speculative",
            batch_size=1,
            concurrency=1,
            input_tokens=8,
            output_tokens=8,
            extra_params={"speculative_decoding": settings},
        )
    )
    metadata = {"speculative_decoding": proof} if proof else {}
    await save(job, result(job, hardware_metadata=metadata))

    content = await download_json(client, await create(client, job))
    note = next(note for note in content["notes"] if "speculative decoding" in note)
    assert expected in note
    assert "eagle3, org/draft, 3 tokens, draft revision v2, eagle_topk 4" in note
    assert ("not confirmed by the worker" in note) is (proof is None)
