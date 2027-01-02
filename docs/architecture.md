# Architecture

## System overview

Three independently deployable services. The API never runs GPU inference;
Celery workers (CPU always-on, GPU optional) pull jobs from Redis,
run inference through an adapter, and persist results to Postgres.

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
  CPU --> TF[Transformers, in the worker]
  GPU --> TF
  CPU --> Servers[vLLM / SGLang / llama.cpp servers]
  GPU --> Servers
```

A run is saved in PostgreSQL before it is queued. If the queue cannot be reached, the
run is marked as failed and the caller gets an error, so no run can wait forever.

## Monorepo layout

See the root [README](../README.md#repository-layout).

## Backend structure (`backend/app`)

| Folder | Content |
|---|---|
| `api/v1/` | One router per resource. `deps.py` has the signed-in user, roles and rate limits |
| `schemas/` | Pydantic request and response models |
| `services/` | Logic that is more than one query: `dispatch.py` (starting jobs), reports, comparisons, insights, Hugging Face client |
| `crud/` | Database access |
| `models/` | SQLAlchemy tables and enums; migrations are in `backend/migrations` |
| `core/` | Settings, errors, sessions, rate limits, middleware, Celery producer |

## Worker structure (`workers/app`)

| Folder | Content |
|---|---|
| `tasks/` | Celery tasks: benchmarks, load tests, quantization, evaluations, inference, monitoring |
| `engines/` | The engine interface and its three implementations |
| `benchmark/` | Running a workload and calculating the metrics |
| `core/config.py`, `db.py` | Settings and database access |

## API contract

Every response uses a consistent envelope:

```json
{ "success": true, "data": { ... }, "error": null }
```

The endpoints are listed in [api.md](api.md).

## Database design

Tables are defined in `backend/app/models` and managed by Alembic
(`backend/migrations`). All timestamps are stored with their time zone.

```mermaid
erDiagram
  models ||--o{ benchmark_jobs : "measured in"
  inference_engines ||--o{ benchmark_jobs : runs
  benchmark_configurations |o--o{ benchmark_jobs : configures
  benchmark_jobs ||--o| benchmark_results : produces
  benchmark_jobs ||--o{ benchmark_metrics : "timings"
  load_tests ||--o{ benchmark_jobs : "one per level"
  quantization_comparisons ||--o{ benchmark_jobs : "one per method"
  benchmark_jobs ||--o{ benchmark_reports : "frozen in"
  evaluation_datasets ||--o{ evaluation_examples : contains
  evaluation_datasets ||--o{ evaluation_runs : "used by"
  evaluation_runs ||--o{ evaluation_responses : produces
```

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

### Runs whose worker stopped

A worker refreshes a lease in Redis every 10 seconds while it works on a run. A
lease that is missing for 60 seconds means that the worker is gone. Another
worker then takes over in one atomic step, which raises the run's `attempt`. All
writes of a run check that number, so a worker that was only cut off for a while
cannot overwrite its successor, a cancellation or a finished result.

| Run | What happens |
|---|---|
| Load test, quantization comparison | Continues after the last finished level or method. The interrupted one is measured from its start |
| Quality evaluation | Continues after the last saved response |
| Single benchmark | Fails with the reason. Two halves with a pause between them are not one measurement |

After three attempts the run fails. A run whose message was lost with Redis is
queued again, or fails if it is older than 24 hours. Repeating a failed run is
always the user's decision and creates a new run.

Quality evaluation adds `evaluation_datasets`, `evaluation_examples`,
`evaluation_runs` and `evaluation_responses`
(`backend/app/models/evaluation_tables.py`). See
[quality-evaluation.md](quality-evaluation.md) for the methodology.

## Inference engines

`workers/app/engines/base.py` defines the interface: `initialize`, `load_model`,
`generate`, `generate_stream`, `get_health`, `get_resource_usage` and `shutdown`. A
benchmark only knows this interface, so a new engine needs one class and an entry in the
factory.

| Engine | Where the model runs | Quantization |
|---|---|---|
| Transformers | In the worker process | FP32, FP16, BF16, INT8, INT4 |
| vLLM | An existing server, OpenAI-compatible API | Fixed when the server starts |
| SGLang | An existing server, native API | Fixed when the server starts |
| llama.cpp | An existing `llama-server`, OpenAI-compatible API | GGUF: Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M, Q2_K, and full precision |

The worker never starts or stops a server. It can tell `llama-server` to load another file.

### GGUF and AWQ

**GGUF** runs in llama.cpp. Transformers can open these files too, but unpacks them to full
precision, so its memory and speed would not be those of the quantized model. Start
`llama-server` without a model and with `--models-dir` (or models in its cache). It then
offers every file it finds, and a quantization comparison loads one file after the other:

```bash
llama-server --models-dir /models/gguf --models-max 1 --n-gpu-layers 99 --host 0.0.0.0
```

`--models-max 1` keeps two models from sharing the GPU during a measurement. The method is
matched with the file name, such as `qwen2.5-0.5b-instruct-q4_k_m.gguf`. If the server has
files of several models, set the engine's model to the part they share:
`qwen2.5-0.5b-instruct`. A method without a file is reported as not supported.

**AWQ and GPTQ** need a checkpoint that was quantized beforehand, served by vLLM or SGLang.
Such a server has one format, so comparing AWQ with FP16 takes two servers and two engines;
compare their runs on the Performance page. If the name of the served model contradicts the
chosen method, the run is refused.

### Speculative decoding

Fixed when a vLLM or SGLang server starts, like its quantization. `detect_speculative` asks
the server what it runs, and the worker refuses the run unless that matches. See
[speculative decoding](advanced-features/speculative-decoding.md).

## Frontend structure

See [frontend/README.md](../frontend/README.md).

## Infrastructure

See [deployment.md](deployment.md) for the steps.

- Frontend: Vercel.
- API/worker: any Docker host — never Vercel serverless for GPU/Celery work.
- DB: managed Postgres, SSL in production.
- Redis: managed Redis in production; `redis:7-alpine` locally.
- Secrets: `.env` per service, never committed (`.env.example` documents keys).
