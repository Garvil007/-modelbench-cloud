# Environment variables

Each service has a `.env.example` to copy. Never commit the copies. In
production, set the variables on the host instead of using files.

## API (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `development` | `development`, `test` or `production`. Production refuses unsafe settings. |
| `DEBUG` | `false` | Logs SQL and shows error details. Not allowed in production. |
| `LOG_LEVEL` | `INFO` | |
| `DATABASE_URL` | local PostgreSQL | **Required in production.** `postgres://`, `postgresql://` and `postgresql+asyncpg://` all work. |
| `REDIS_URL` | `redis://localhost:6379/0` | **Required in production.** `rediss://` for TLS. |
| `JWT_SECRET` | development value | **Required in production**, 32+ random characters. Signs sessions; keep it secret. |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | **Required in production.** JSON array of the site's origins. |
| `JWT_TTL_MINUTES` | `720` | How long a sign-in lasts. |
| `DB_POOL_SIZE`, `DB_MAX_OVERFLOW` | `5`, `5` | Database connections per process: kept open, and extra under load. |
| `RATE_LIMIT_PER_MINUTE` | `300` | Requests per user. |
| `RATE_LIMIT_JOBS_PER_MINUTE` | `20` | Started jobs per user. |
| `RATE_LIMIT_LOGIN_PER_MINUTE` | `10` | Sign-in attempts per address, and per account. |
| `MAX_REQUEST_BYTES` | `1048576` | Largest request body. |
| `MAX_DATASET_REQUEST_BYTES` | `16777216` | Largest dataset upload. |
| `HUGGINGFACE_TOKEN` | unset | Only for gated or private models in the model search. |
| `PORT` | `8000` | Port in the container. Most hosts set it. |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1` | Proxies whose `X-Forwarded-For` is believed. See [deployment](deployment.md#client-addresses-behind-a-proxy). |
| `MODELBENCH_USER_PASSWORD` | unset | Password for `app.cli`, instead of a prompt. Do not leave it set. |

## Workers (`workers/.env`, `infrastructure/worker.env`)

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL`, `REDIS_URL` | local services | The same database and Redis as the API. |
| `LOG_LEVEL` | `INFO` | |
| `WORKER_QUEUE` | `celery` | `celery` for jobs that need no GPU, `gpu` for GPU jobs. Set by the GPU image. |
| `WORKER_CONCURRENCY` | `1` | CPU image only. More than 1 distorts measurements. |
| `ALLOWED_MODEL_IDS` | `["sshleifer/tiny-gpt2"]` | Hugging Face models the worker may download and run. |
| `ALLOWED_ENGINE_HOSTS` | `["localhost","127.0.0.1","host.docker.internal"]` | vLLM, SGLang and llama.cpp hosts it may connect to. |
| `ENGINE_API_KEY_*` | unset | Keys for those servers, referenced from the engine's `api_key` as `env:ENGINE_API_KEY_NAME`. |
| `GPU_MONITOR_INTERVAL_SECONDS` | `5` | Time between hardware readings. |
| `GPU_MONITOR_RETENTION_HOURS` | `24` | How long readings are kept. |
| `EVALUATION_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Any [fastembed](https://qdrant.github.io/fastembed/) model, for semantic similarity. |
| `HF_HOME`, `FASTEMBED_CACHE_PATH` | `/models/...` in the images | Where downloaded models are kept. Must be real environment variables, not only in `.env`. |
| `HF_TOKEN` | unset | Only for gated models in `ALLOWED_MODEL_IDS`. |

## Frontend (`frontend/.env.local`, Vercel project settings)

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` in development | **Required for production builds.** The API's public address. Compiled into the site and visible to everyone. |

Scripts in `scripts/`: `MODELBENCH_EMAIL`, `MODELBENCH_PASSWORD` and `MODELBENCH_API_URL`
(default `http://127.0.0.1:8000`; on Windows `localhost` is much slower).

End-to-end tests: `E2E_BASE_URL`, `E2E_API_URL`, `E2E_EMAIL`, `E2E_PASSWORD`.

## Docker Compose (`.env`)

| Variable | Default | Description |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | `modelbench` | Local database only. |
| `FRONTEND_PORT`, `API_PORT` | `3000`, `8000` | Host ports. A change needs `--build`, since the site contains the API address. |
| `POSTGRES_PORT`, `REDIS_PORT` | `15432`, `6379` | Host ports. |
| `INSTALL_TRANSFORMERS` | `1` | `0` builds a CPU worker without torch. |
