# Architecture

## System overview

Three independently deployable services. The API never runs GPU inference;
Celery workers (CPU always-on, GPU optional/local) pull jobs from Redis,
run inference through an adapter, and persist results to Postgres.

```
Frontend (Next.js, Vercel)
   │ HTTP / WebSocket
   ▼
API (FastAPI, Docker) ──► PostgreSQL (benchmark configs, results)
   │ enqueue
   ▼
Redis (queue + cache)
   │ consume
   ▼
Celery Worker (CPU) / GPU Worker (optional)
   │ adapter pattern
   ▼
Transformers / vLLM / SGLang
```

## Monorepo layout

See the root [README](../README.md#monorepo-layout).

## Backend structure (`backend/app`)

```
app/
├── main.py            # create_app() factory, CORS, router mounting
├── core/
│   ├── config.py       # Pydantic settings (env-driven)
│   └── logging.py
├── db/
│   ├── session.py       # async SQLAlchemy engine/session + health check
│   └── redis.py         # Redis client + health check
├── api/v1/
│   ├── router.py        # aggregates sub-routers under /api/v1
│   └── health.py
├── schemas/              # Pydantic request/response models
└── models/               # SQLAlchemy ORM models (added Day 2)
```

## Worker structure (`workers/app`)

```
app/
├── celery_app.py     # Celery instance, Redis broker/backend
├── core/config.py
├── tasks/
│   └── health.py      # ping task
└── healthcheck.py      # python -m app.healthcheck — broker-level liveness check
```

## API contract

Every response uses a consistent envelope:

```json
{ "success": true, "data": { ... }, "error": null }
```

Day 1 endpoints:

- `GET /api/v1/health` → `{ status: "ok"|"degraded", database: bool, redis: bool }`

Full planned API surface (models, benchmark configs, jobs, analytics,
reports) is implemented across later milestones — see Roadmap below.

## Database design

Core tables (`models`, `benchmark_configs`, `benchmark_jobs`,
`benchmark_results`, `gpu_telemetry`, `quality_evaluations`, `reports`) are
introduced in Day 2 with Alembic migrations. Every `benchmark_jobs` row
carries a `data_mode` (`real` / `demo` / `unavailable`) so the UI never
presents fabricated numbers as real measurements.

## Inference adapter pattern

```python
class InferenceAdapter(ABC):
    def load(self, model_cfg) -> None: ...
    def generate(self, prompts, params) -> GenerationResult: ...
    def get_memory_stats(self) -> MemoryStats: ...
    def unload(self) -> None: ...
```

`TransformersAdapter`, `VLLMAdapter`, `SGLangAdapter` implement this
independently; a worker task selects one by `engine_id` at runtime.

## Frontend component architecture

```
components/
├── layout/      app-sidebar, topbar, page-header
├── ui/           shadcn/ui primitives
└── data-display/ empty-state, (metric-card, data-mode-badge — later)
```

Theme: light default, warm off-white background, indigo/violet accent,
dark-mode variant via `next-themes` (see `src/app/globals.css`).

## Development roadmap

| Day | Milestone |
|---|---|
| 1 | Monorepo scaffold, Docker Compose, Next.js + FastAPI + worker skeletons |
| 2 | DB schema + Alembic migrations, SQLAlchemy models |
| 3 | Auth (register/login/JWT) |
| 4 | Model registry CRUD |
| 5 | Benchmark config CRUD, prompt sets |
| 6 | Celery queue wiring, job enqueue/status API |
| 7 | Transformers adapter (real CPU inference), results persisted |
| 8 | Job status UI + polling |
| 9 | WebSocket live job updates |
| 10 | GPU monitoring (NVML), GPU dashboard |
| 11 | vLLM adapter, quantization comparison |
| 12 | SGLang adapter, inference engine comparison |
| 13 | Quality evaluation module, analytics/compare page |
| 14 | Report generation, settings page, polish |

## Infrastructure

- Frontend: Vercel.
- API/worker: any Docker host — never Vercel serverless for GPU/Celery work.
- DB: managed Postgres, SSL in production.
- Redis: managed Redis in production; `redis:7-alpine` locally.
- Secrets: `.env` per service, never committed (`.env.example` documents keys).
