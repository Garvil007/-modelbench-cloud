# ModelBench Cloud

Cloud-based LLM inference benchmarking and model evaluation platform. Compare
open-weight models, inference engines (Transformers / vLLM / SGLang),
quantization formats, and hardware across latency, throughput, memory, and
response quality — with async, GPU-aware job execution and real (never
fabricated) measurements.

> **Status: Day 1 foundation.** Business features (model registry, benchmark
> execution, analytics, etc.) are not implemented yet. This milestone sets up
> the monorepo skeleton: frontend shell, backend API with a real health
> check, and a worker package ready to run async jobs.

## Monorepo layout

```
modelbench-cloud/
├── frontend/        Next.js (App Router, TS, Tailwind, shadcn/ui)
├── backend/         FastAPI (Pydantic, SQLAlchemy async, Redis)
├── workers/         Celery worker package (async benchmark execution)
├── infrastructure/  Dockerfiles
├── docs/            Architecture & setup docs
└── docker-compose.yml
```

## Prerequisites

- Node.js 20+ and npm
- Python 3.12+
- Docker + Docker Compose (for Postgres/Redis, or full stack)

## Quick start (Docker Compose — api + worker + postgres + redis)

```bash
cp backend/.env.example backend/.env
cp workers/.env.example workers/.env
docker compose up --build
```

API: http://localhost:8000/docs · Health: http://localhost:8000/api/v1/health

## Quick start (frontend, run independently)

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Frontend: http://localhost:3000

## Running backend locally without Docker

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # venv/bin/activate on macOS/Linux
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

## Running the worker locally without Docker

```bash
cd workers
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
celery -A app.celery_app worker --loglevel=info
```

Health check: `python -m app.healthcheck` (exits 0 if a worker responds).

## Tests

```bash
# frontend
cd frontend && npm test

# backend
cd backend && venv\Scripts\python -m pytest -v

# workers
cd workers && venv\Scripts\python -m pytest -v
```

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
- [Installation](docs/installation.md)
- [Quality evaluation methodology](docs/quality-evaluation.md)
- [Performance analytics](docs/performance-analytics.md)
- [Benchmark reports](docs/benchmark-reports.md)
- [Environment variables](docs/environment-variables.md)

## Roadmap

See [docs/architecture.md](docs/architecture.md#development-roadmap) for the
full 14-day milestone plan.
