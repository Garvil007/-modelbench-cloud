# Environment variables

Never commit `.env` / `.env.local` files. Each service has a `.env.example`
documenting its own variables; copy it and fill in real values.

## Frontend (`frontend/.env.example` → `.env.local`)

| Variable | Description | Local default |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | Base URL of the FastAPI backend | `http://localhost:8000` |
| `NEXT_PUBLIC_WS_URL` | WebSocket URL for live job status | `ws://localhost:8000` |

## Backend (`backend/.env.example` → `.env`)

| Variable | Description | Local default |
|---|---|---|
| `ENVIRONMENT` | `development` / `production` | `development` |
| `DEBUG` | Enables SQL echo + FastAPI debug mode | `true` |
| `LOG_LEVEL` | Python logging level | `INFO` |
| `CORS_ORIGINS` | JSON array of allowed origins | `["http://localhost:3000"]` |
| `DATABASE_URL` | Async SQLAlchemy URL (asyncpg driver) | `postgresql+asyncpg://modelbench:modelbench@localhost:15432/modelbench` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379/0` |
| `HUGGINGFACE_TOKEN` | Optional access token; only needed to view gated/private Hugging Face models you have access to. Public search/detail works without it. | unset |

Local Postgres is mapped to host port `15432` (not the default `5432`) in
`docker-compose.yml` to avoid colliding with another local Postgres install.

## Workers (`workers/.env.example` → `.env`)

| Variable | Description | Local default |
|---|---|---|
| `REDIS_URL` | Celery broker + result backend | `redis://localhost:6379/0` |
| `DATABASE_URL` | Sync SQLAlchemy URL (psycopg2 driver) used by benchmark tasks | `postgresql+psycopg2://modelbench:modelbench@localhost:15432/modelbench` |
| `LOG_LEVEL` | Python logging level | `INFO` |
| `EVALUATION_EMBEDDING_MODEL` | Any [fastembed](https://qdrant.github.io/fastembed/) text model, used for semantic similarity | `sentence-transformers/all-MiniLM-L6-v2` |
| `FASTEMBED_CACHE_PATH` | Where the embedding model is stored. Must be a real environment variable (not only in `.env`). Point it at a persistent folder to avoid downloading again. | system temp folder |

## Root (`.env.example` → `.env`, optional)

Only used by `docker-compose.yml` to set Postgres credentials for the
`postgres` service and to build the `api` container's `DATABASE_URL`.

| Variable | Description | Local default |
|---|---|---|
| `POSTGRES_USER` | Postgres superuser | `modelbench` |
| `POSTGRES_PASSWORD` | Postgres password | `modelbench` |
| `POSTGRES_DB` | Database name | `modelbench` |

Postgres is exposed on host port `15432` (see note above); Redis stays on
the default `6379`.

In production, replace every local default with a real managed Postgres /
Redis URL and a locked-down `CORS_ORIGINS` list — never widen CORS with
credentials enabled.
