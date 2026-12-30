"""Runs the experiments of docs/technical-report.md on real hardware and saves
everything the API returned, unedited. Needs a connected GPU worker.

    python scripts/run_experiments.py --output docs/experiments/my-machine.json

The runs use the public API, so they also appear on the site.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from api_client import ApiError, Client

DATASET = Path(__file__).parent / "data" / "basic_knowledge.jsonl"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
WORKLOAD = {"input_tokens": 128, "output_tokens": 64, "max_output_tokens": 64, "temperature": 0.0}
REPEATS = 3
METHODS = ["fp32", "fp16", "bf16", "int8", "int4"]
EVALUATED_METHODS = ["fp16", "fp32", "int8", "int4"]
CONCURRENCY_LEVELS = [1, 2, 4, 8]


def _engine(client: Client, device: str) -> str:
    name = f"qwen2.5-0.5b-{device}"
    return client.ensure(
        "/engines",
        lambda item: item["name"] == name,
        {
            "name": name,
            "engine_type": "transformers",
            "model_path": MODEL,
            "device": device,
            "timeout_seconds": 300,
        },
    )


def _benchmark(client: Client, target: dict, requests: int, label: str) -> dict:
    body = {**target, **WORKLOAD, "num_requests": requests, "concurrency": 1}
    job_id = client.run("/benchmarks", body, label)
    return client.get(f"/benchmarks/{job_id}/results")


def _save(output: Path, results: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def run(client: Client, output: Path) -> None:
    """Saves after every step, so that an interruption keeps what was measured."""
    model_id = client.ensure(
        "/models?limit=200",
        lambda item: item["hf_model_id"] == MODEL,
        {"hf_model_id": MODEL},
        create="/models/from-huggingface",
    )
    dataset_id = client.ensure(
        "/evaluation-datasets",
        lambda item: item["name"] == "Basic knowledge",
        {"name": "Basic knowledge", "jsonl": DATASET.read_text(encoding="utf-8")},
    )
    gpu = {"model_id": model_id, "inference_engine_id": _engine(client, "cuda")}
    cpu = {"model_id": model_id, "inference_engine_id": _engine(client, "cpu")}

    # The first run also downloads the model and wakes the GPU. It is not used.
    _benchmark(client, gpu, 2, "Warm-up")

    results: dict = {"started_at": datetime.now(UTC).isoformat(), "model": MODEL}
    results["gpu_repeats"] = [
        _benchmark(client, gpu, 20, f"GPU, repeat {i + 1} of {REPEATS}") for i in range(REPEATS)
    ]
    results["gpu_devices"] = client.get("/gpu/devices")
    _save(output, results)
    comparison = {**gpu, **WORKLOAD, "num_requests": 10, "quantization_methods": METHODS}
    comparison["baseline_quantization"] = "fp16"
    comparison_id = client.run("/quantization-comparisons", comparison, "Quantization")
    results["quantization"] = client.get(f"/quantization-comparisons/{comparison_id}/results")
    _save(output, results)

    sweep = {**gpu, **WORKLOAD, "num_requests": 16, "concurrency_levels": CONCURRENCY_LEVELS}
    sweep["name"] = "Qwen2.5-0.5B on GPU, FP16"
    load_test_id = client.run("/load-tests", sweep, "Load test")
    results["load_test"] = client.get(f"/load-tests/{load_test_id}/results")
    _save(output, results)

    results["evaluations"] = []
    for method in EVALUATED_METHODS:
        body = {**gpu, "dataset_id": dataset_id, "quantization": method, "max_output_tokens": 32}
        body |= {"name": f"Basic knowledge, {method.upper()}", "semantic_enabled": False}
        if results["evaluations"]:
            body["baseline_run_id"] = results["evaluations"][0]["run"]["id"]
        run_id = client.run("/evaluations", body, f"Evaluation, {method.upper()}")
        results["evaluations"].append(
            {
                "run": client.get(f"/evaluations/{run_id}"),
                "responses": client.get(f"/evaluations/{run_id}/responses?limit=100"),
            }
        )
        _save(output, results)
    results["cpu"] = _benchmark(client, cpu, 10, "CPU")
    results["finished_at"] = datetime.now(UTC).isoformat()
    _save(output, results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = Client.from_environment()
    if not client.get("/health")["gpu_worker"]:
        raise SystemExit("No GPU worker is connected. Nothing was run.")
    run(client, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    try:
        main()
    except ApiError as error:
        raise SystemExit(f"The experiments stopped. {error}") from error
