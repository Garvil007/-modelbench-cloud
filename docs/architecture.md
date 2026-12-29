# Architecture

## System overview

Three independently deployable services. The API never runs GPU inference;
Celery workers (CPU always-on, GPU optional) pull jobs from Redis,
run inference through an adapter, and persist results to Postgres.

```
Frontend (Next.js, Vercel)
   │ HTTPS, bearer token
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
├── main.py            # create_app() factory, CORS, router mounting, error handlers
├── core/
│   ├── config.py       # Pydantic settings (env-driven)
│   ├── logging.py
│   ├── exceptions.py    # NotFoundError/ConflictError -> ApiEnvelope handlers
│   ├── security.py      # password hashing, session tokens
│   ├── rate_limit.py    # per-minute limits kept in Redis
│   ├── middleware.py    # request size limit, security headers
│   └── celery_client.py # thin Celery producer (send_task / revoke)
├── db/
│   ├── session.py       # async SQLAlchemy engine/session + health check
│   └── redis.py         # Redis client + health check
├── api/v1/
│   ├── router.py        # aggregates sub-routers under /api/v1
│   ├── health.py
│   ├── models.py         # GET/POST /models, GET /models/{id}, POST /models/from-huggingface
│   ├── benchmarks.py     # GET/POST /benchmarks, /{id}, /{id}/cancel, /{id}/results
│   ├── gpu.py             # GET /gpu/devices
│   └── huggingface.py     # GET /huggingface/models (search), /huggingface/models/{id} (detail)
├── services/
│   └── huggingface_client.py # Hugging Face Hub API client (search, detail, Redis cache)
├── crud/crud.py          # async DB operations used by the routers
├── schemas/              # Pydantic request/response models
└── models/               # SQLAlchemy ORM models (tables.py, enums.py, base.py)
```

## Worker structure (`workers/app`)

```
app/
├── celery_app.py     # Celery instance, Redis broker/backend, task registry
├── core/config.py     # includes DATABASE_URL (sync, psycopg2) for the worker
├── db.py              # sync SQLAlchemy engine used by benchmark tasks
└── tasks/
    ├── health.py        # ping task
    └── benchmarks.py     # benchmarks.run — the real benchmark execution task
```

## API contract

Every response uses a consistent envelope:

```json
{ "success": true, "data": { ... }, "error": null }
```

Implemented endpoints:

- `GET /api/v1/health` → `{ status, database, redis, worker, gpu_worker }`
- `POST /api/v1/auth/login`, `GET /api/v1/auth/me`
- `GET /api/v1/models`, `POST /api/v1/models`, `GET /api/v1/models/{id}`
- `POST /api/v1/models/from-huggingface` — registers a model from the Hugging Face Hub
- `GET /api/v1/huggingface/models` — search the Hub (filters: `q`, `task`, `architecture`, `min_params`, `max_params`; paginated)
- `GET /api/v1/huggingface/models/{hf_model_id}` — full metadata for one Hub model
- `GET /api/v1/benchmarks`, `POST /api/v1/benchmarks`
- `GET /api/v1/benchmarks/{job_id}`
- `POST /api/v1/benchmarks/{job_id}/cancel`
- `GET /api/v1/benchmarks/{job_id}/results`
- `GET /api/v1/gpu/devices`
- `GET /api/v1/evaluation-datasets`, `POST /api/v1/evaluation-datasets`
- `GET /api/v1/evaluation-datasets/{id}`, `DELETE /api/v1/evaluation-datasets/{id}`, `GET /api/v1/evaluation-datasets/{id}/examples`
- `GET /api/v1/evaluations`, `POST /api/v1/evaluations`, `GET /api/v1/evaluations/{id}`
- `POST /api/v1/evaluations/{id}/cancel`, `GET /api/v1/evaluations/{id}/responses`
- `GET /api/v1/evaluations/{id}/comparison`, `GET /api/v1/evaluations/{id}/comparison/examples`

Every endpoint except `/health` and `/auth/login` needs
`Authorization: Bearer <token>`.

Full interactive docs outside production: `GET /docs` and `GET /openapi.json`.

## Database design

All 10 tables (`users`, `models`, `inference_engines`, `benchmark_jobs`,
`benchmark_configurations`, `benchmark_results`, `benchmark_metrics`,
`gpu_devices`, `evaluation_results`, `benchmark_reports`) are defined in
`backend/app/models/tables.py` and managed via Alembic (`backend/migrations`).
`benchmark_jobs.status` is a native Postgres enum (`job_status`) with the 7
values from the spec (`pending`…`cancelled`).

`models.source` is a native Postgres enum (`model_source`: `manual` |
`huggingface`) that cleanly separates models the user typed in by hand from
ones registered out of the Hugging Face Hub catalog. HF-sourced rows also
carry `hf_model_id` (unique), `author`, `architecture`, `task`, `license`,
`downloads`, `tags`, `model_format`, `quantization_formats`, `model_url` and
`estimated_memory_gb` — metadata fetched live from the Hub and cached in
Redis, never fabricated. Only models the user explicitly registers are
written to Postgres; a Hub search result stays ephemeral (Redis-cached)
until it's registered.

Jobs run on the real inference engine and store only what was measured; a value
that could not be measured is left out.

Two queues connect the API and the workers: `gpu` for engines whose `device`
starts with `cuda`, and `celery` for everything else. Each worker refreshes a
Redis key that expires after 30 seconds. The API uses it to report connected
workers and refuses GPU jobs without a GPU worker. Workers check the model or
server of each job against their own allowlist before running it.

Quality evaluation adds `evaluation_datasets`, `evaluation_examples`,
`evaluation_runs` and `evaluation_responses`
(`backend/app/models/evaluation_tables.py`). See
[quality-evaluation.md](quality-evaluation.md) for the methodology.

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

See [deployment.md](deployment.md) for the steps.

- Frontend: Vercel.
- API/worker: any Docker host — never Vercel serverless for GPU/Celery work.
- DB: managed Postgres, SSL in production.
- Redis: managed Redis in production; `redis:7-alpine` locally.
- Secrets: `.env` per service, never committed (`.env.example` documents keys).
