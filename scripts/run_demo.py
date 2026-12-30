"""Fills a local ModelBench with a small, clearly labelled demo. See docs/demo.md.

Every run uses the demo engine from mock_engine.py, which has no model behind it.
The engine is registered with `is_demo`, so the site, reports and exports label
its results as demo data and never compare them with real ones.
"""

from pathlib import Path

from api_client import ApiError, Client

DATASET = Path(__file__).parent / "data" / "demo_dataset.jsonl"
MODEL_NAME = "Demo model (sample data)"
ENGINE_NAME = "demo-engine"
ENGINE_URL = "http://demo-engine:9000/v1"
WORKLOAD = {"input_tokens": 64, "output_tokens": 48, "temperature": 0.0}


def main() -> None:
    client = Client.from_environment()
    model_id = client.ensure(
        "/models?limit=200",
        lambda item: item["name"] == MODEL_NAME,
        {
            "name": MODEL_NAME,
            "provider": "demo",
            "description": "Not a real model. Its results come from scripts/mock_engine.py.",
        },
    )
    engine_id = client.ensure(
        "/engines",
        lambda item: item["name"] == ENGINE_NAME,
        {
            "name": ENGINE_NAME,
            "engine_type": "vllm",
            "endpoint_url": ENGINE_URL,
            "description": "Sample text at a fixed pace, no model.",
            "is_demo": True,
        },
    )
    dataset_id = client.ensure(
        "/evaluation-datasets",
        lambda item: item["name"] == "Demo questions",
        {"name": "Demo questions", "jsonl": DATASET.read_text(encoding="utf-8")},
    )
    target = {"model_id": model_id, "inference_engine_id": engine_id}

    baseline_id = client.run(
        "/benchmarks", {**target, **WORKLOAD, "num_requests": 20, "concurrency": 1}, "Benchmark 1"
    )
    job_id = client.run(
        "/benchmarks", {**target, **WORKLOAD, "num_requests": 40, "concurrency": 8}, "Benchmark 2"
    )
    client.run(
        "/load-tests",
        {
            **target,
            **WORKLOAD,
            "name": "Demo concurrency sweep",
            "concurrency_levels": [1, 2, 4, 8, 16],
            "num_requests": 32,
        },
        "Load test",
    )
    client.run(
        "/evaluations",
        {**target, "dataset_id": dataset_id, "name": "Demo evaluation", "semantic_enabled": False},
        "Quality evaluation",
    )
    report = client.post(
        "/reports",
        {"job_id": job_id, "baseline_job_id": baseline_id, "title": "Demo report (sample data)"},
    )
    print(f"Report created: {report['title']}")
    print("Done. Open the site and sign in; docs/demo.md has the walkthrough.")


if __name__ == "__main__":
    try:
        main()
    except ApiError as error:
        raise SystemExit(f"The demo stopped. {error}") from error
