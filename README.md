# ModelBench Cloud

Measure how open-weight language models run on your own hardware: latency, time to first
token, throughput, memory, behavior under load, and what quantization costs in quality.

![Overview page](docs/screenshots/overview.png)

**Status:** version 1.0, for self-hosting. There is no public instance. GPU inference is
only available while you have a GPU worker connected, and the app shows whether that is
the case.

## The problem

"How fast is this model?" has no single answer. It depends on the hardware, the engine,
the number format, the prompt and how many people ask at once. Published numbers rarely
match your setup, and quick scripts tend to mix up things that should be kept apart:
download time with load time, waiting with latency, estimated with measured tokens.

ModelBench runs the same workload against different models, engines and settings, keeps
every configuration with its result, and is strict about what a number means:

- What was not measured is shown as missing, never as zero.
- Estimated token counts are marked as estimates.
- Comparisons warn when something else differs between the runs.
- Sample data is labelled, and reports never compare it with real measurements.

## Features

| | |
|---|---|
| **Benchmarks** | Latency and TTFT (average, P50 to P99), throughput, errors, queue wait |
| **Load testing** | One workload at rising concurrency, up to 12 levels |
| **Quantization** | FP32, FP16, BF16, INT8 and INT4: speed, load time, memory, quick check |
| **Speculative decoding** | EAGLE-3, EAGLE, Medusa or a draft model on a vLLM or SGLang server, checked before the run. [What is supported](docs/advanced-features/speculative-compatibility.md) |
| **Quality evaluation** | Your own JSONL datasets: exact match, JSON schema, ROUGE-L, semantic similarity, optional LLM judge, regression against a baseline |
| **Performance analytics** | Compare by model, engine, format, hardware or workload, with rule-based insights that show their limits |
| **Reports** | Frozen results as PDF, JSON or CSV, with a baseline comparison |
| **GPU monitoring** | Memory, utilization, temperature and power of the GPU worker |
| **Model registry** | Search the Hugging Face Hub and register models |
| **Playground** | One prompt, streamed measurements |
| **Engines** | Transformers in the worker, or an existing vLLM, SGLang or llama.cpp (GGUF) server |

## Screenshots

These show the [demo](docs/demo.md), with sample data, and the
[real experiments](docs/technical-report.md).

| | |
|---|---|
| ![Quantization comparison](docs/screenshots/quantization.png) Quantization, measured on an RTX 3050 | ![Load test](docs/screenshots/load-testing.png) Load test, demo data |
| ![Benchmark result](docs/screenshots/benchmark.png) Benchmark result | ![Performance page](docs/screenshots/performance.png) Performance analytics |
| ![Quality evaluation](docs/screenshots/quality.png) Quality evaluation | ![Report](docs/screenshots/report.png) Report |

## Architecture

```mermaid
flowchart LR
  Browser --> Frontend[Next.js frontend]
  Browser -->|HTTPS, bearer token| API[FastAPI]
  API --> PG[(PostgreSQL)]
  API -->|jobs| Redis[(Redis)]
  Redis -->|queue: celery| CPU[CPU worker]
  Redis -->|queue: gpu| GPU[GPU worker]
  CPU --> PG
  GPU --> PG
  CPU --> Engines[Transformers, vLLM, SGLang, llama.cpp]
  GPU --> Engines
```

The API never runs a model. Workers take jobs from the queue, one at a time so that runs
do not disturb each other, and only make outgoing connections. More in
[docs/architecture.md](docs/architecture.md).

**Stack:** Next.js 16, React 19, TypeScript, Tailwind CSS, Recharts · FastAPI, SQLAlchemy,
Alembic, Pydantic · Celery, Redis, PostgreSQL 16 · PyTorch, Transformers, bitsandbytes ·
Docker Compose, GitHub Actions · pytest, Vitest, Playwright

### Repository layout

```
├── frontend/        Next.js site
├── backend/         FastAPI application and migrations
├── workers/         Celery worker, engines, metrics, evaluation
├── scripts/         Demo and experiment scripts, demo engine
├── infrastructure/  Dockerfiles and compose files
├── docs/            Documentation and raw experiment results
└── docker-compose.yml, render.yaml
```

## Quick start with Docker

Needs Docker with Compose 2.24 or newer.

```bash
git clone https://github.com/Garvil007/-modelbench-cloud.git modelbench-cloud
cd modelbench-cloud
docker compose up --build -d
docker compose exec api python -m app.cli create-user --email you@example.com --role admin
```

Open http://localhost:3000 and sign in. The **Get started** list leads you to your first
report.

To see the app with content first, follow the [demo walkthrough](docs/demo.md). It needs
no GPU and no model.

### GPU worker

Needs an NVIDIA GPU, driver 550 or newer and the NVIDIA Container Toolkit (part of Docker
Desktop on Windows with WSL 2).

```bash
docker compose --profile gpu up --build -d
```

The image is about 10 GB. The worker refuses to start without CUDA. Workers only load
models listed in `ALLOWED_MODEL_IDS` (`workers/.env`). A GPU worker can also run on
[another machine](docs/deployment.md#4-gpu-worker-optional).

## Local development

```bash
docker compose up -d postgres redis
cd backend  && pip install -r requirements-dev.txt && alembic upgrade head && uvicorn app.main:app --reload
cd workers  && pip install -r requirements-dev.txt && celery -A app.celery_app worker --concurrency=1
cd frontend && npm ci && npm run dev
```

Run each service in its own terminal, and use a virtual environment per Python service.
[docs/installation.md](docs/installation.md) has the full steps, the test database and all
test commands. CI runs linting, type checks, unit, database and browser tests.

## How it measures

A run loads the model, sends one warm-up request that is thrown away, and then sends the
configured requests with at most `concurrency` at a time.

| Metric | Definition |
|---|---|
| Latency | From sending a request to the end of its response, without waiting for a slot |
| Time to first token | From sending a request to the first piece of text |
| Output throughput | Output tokens of all successful requests / duration of the run |
| Queue wait | Time until a request got a free slot |
| P50 to P99 | Nearest rank, so always a measured value |
| Error rate | Failed requests / all requests |
| Peak GPU memory | The most memory PyTorch allocated, or the device's peak from monitoring |

All definitions, and what makes a comparison unfair: [docs/methodology.md](docs/methodology.md).
Quality metrics: [docs/quality-evaluation.md](docs/quality-evaluation.md).

## Measured results

Qwen2.5-0.5B-Instruct with the Transformers engine on an RTX 3050 Laptop GPU (4 GB), 10
requests per format, one at a time, 144 input and 64 output tokens:

| Format | Output tokens/s | P95 latency | Peak GPU memory |
|---|---|---|---|
| FP32 | 13.9 | 4.9 s | 1907 MB |
| FP16 | 16.6 | 4.4 s | 966 MB |
| BF16 | 16.9 | 4.2 s | 966 MB |
| INT8 (bitsandbytes) | 3.5 | 18.6 s | 621 MB |
| INT4 (bitsandbytes) | 13.5 | 5.1 s | 474 MB |

On this machine quantization saved memory and cost speed. Three identical FP16 runs
differed by up to 11%, so small differences in the table mean nothing. The GPU was only
about a third busy, so these numbers show the limits of this setup and not of the GPU.
All experiments, answers and caveats are in the [technical report](docs/technical-report.md).

## API

Everything the site does is available under `/api/v1`: start a run with a `POST`, then ask
for it until it is finished. Interactive documentation is at http://localhost:8000/docs.
Overview and examples: [docs/api.md](docs/api.md).

## Deployment

The site runs on Vercel or any Node.js host, the API and workers on any Docker host, with
managed PostgreSQL and Redis. `render.yaml` describes the API, worker and databases for
Render. Steps, security notes and checks: [docs/deployment.md](docs/deployment.md).

## Limitations

- CI tests vLLM, SGLang and llama.cpp against simulated servers. The checks against real ones run by
  hand, with one small model; see [docs/testing.md](docs/testing.md) for what they covered.
- The check of a server's speculative decoding was tested with a real vLLM server, but no
  benchmark was measured with a real draft model yet. The acceptance rate is not collected.
- The Transformers engine does not batch requests. It shows how a model runs, not what a
  serving engine reaches.
- One worker runs one job at a time. Another worker continues a load test,
  comparison or evaluation whose worker stopped; a single benchmark fails instead.
- Workloads are closed loops with one repeated prompt. There is no arrival rate and no
  replay of real traffic.
- Every signed-in user sees all results. There are no teams or private projects.
- GPU monitoring covers NVIDIA GPUs on the worker's own machine.
- Results are not averaged over repeated runs. Repeat a run yourself to see how much it varies.

## Possible next steps

- Repeated runs with confidence intervals
- Open workloads with an arrival rate, and prompts of mixed length
- Energy per token from the power readings
- `HttpOnly` cookie sessions when site and API share a domain

## Documentation

[Installation](docs/installation.md) ·
[Demo](docs/demo.md) ·
[Architecture](docs/architecture.md) ·
[API](docs/api.md) ·
[Methodology](docs/methodology.md) ·
[Technical report](docs/technical-report.md) ·
[Quality evaluation](docs/quality-evaluation.md) ·
[Analytics](docs/performance-analytics.md) ·
[Reports](docs/benchmark-reports.md) ·
[Speculative decoding](docs/advanced-features/speculative-decoding.md) ·
[Deployment](docs/deployment.md) ·
[Environment variables](docs/environment-variables.md) ·
[Troubleshooting](docs/troubleshooting.md)

## License

[MIT](LICENSE)
