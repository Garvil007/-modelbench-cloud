# ModelBench Cloud

Cloud-based LLM inference benchmarking and model evaluation platform. Compare
open-weight models, inference engines (Transformers / vLLM / SGLang),
quantization formats, and hardware across latency, throughput, memory, and
response quality — with async, GPU-aware job execution and real (never
fabricated) measurements.

GPU inference is only available while a GPU worker is connected. The API and the
site report the actual state, and GPU jobs are refused otherwise.

## Monorepo layout

```
modelbench-cloud/
├── frontend/        Next.js (App Router, TS, Tailwind, shadcn/ui)
├── backend/         FastAPI (Pydantic, SQLAlchemy async, Redis)
├── workers/         Celery worker package (async benchmark execution)
├── infrastructure/  Dockerfiles, compose file for remote workers
├── docs/            Setup, deployment and reference docs
├── render.yaml      Hosting blueprint for the API, worker and databases
└── docker-compose.yml
```

## Quick start

```bash
docker compose up --build
docker compose exec api python -m app.cli create-user --email you@example.com --role admin
```

Open http://localhost:3000 and sign in. [Local setup](docs/installation.md)
covers running the services without Docker, the GPU worker and the tests.

## Lint & format

```bash
# frontend
cd frontend && npm run lint && npm run format

# backend / workers
venv\Scripts\python -m ruff check app tests
venv\Scripts\python -m black app tests
venv\Scripts\python -m mypy app   # backend only
```

## Documentation

- [Architecture](docs/architecture.md)
- [Local setup and tests](docs/installation.md)
- [Production deployment](docs/deployment.md)
- [Environment variables](docs/environment-variables.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Quality evaluation methodology](docs/quality-evaluation.md)
- [Performance analytics](docs/performance-analytics.md)
- [Benchmark reports](docs/benchmark-reports.md)

## Roadmap

See [docs/architecture.md](docs/architecture.md#development-roadmap) for the
full 14-day milestone plan.
