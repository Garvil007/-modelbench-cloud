# Production deployment

| Part | Where it runs | Built from |
|---|---|---|
| Frontend | Vercel | `frontend/` |
| API | Any Docker host | `infrastructure/docker/Dockerfile.api` |
| CPU worker | Any Docker host | `infrastructure/docker/Dockerfile.worker` |
| GPU worker (optional) | A machine with an NVIDIA GPU | `infrastructure/docker/Dockerfile.worker-gpu` |
| PostgreSQL 16, Redis 7 | Managed services | - |

`render.yaml` sets up the API, the CPU worker, PostgreSQL and Redis on
[Render](https://render.com). It creates paid resources. Any other Docker host
works with the same images; follow the steps below by hand.

Without a GPU worker the platform runs CPU jobs only. The API refuses GPU jobs
with a clear message, and the site shows the GPU worker as not connected.

## 1. PostgreSQL and Redis

- **PostgreSQL:** use the *direct* or *session* connection string. A pooler in
  transaction mode (PgBouncer, Neon's `-pooler` host, Supabase port 6543) breaks
  asyncpg's prepared statements. Copy the URL as the provider shows it; the
  `postgres://` prefix and `?sslmode=require` are both understood.
- **Connections:** each API process uses up to `DB_POOL_SIZE + DB_MAX_OVERFLOW`
  (10 by default), and each worker up to 8. Stay below the plan's limit.
- **Redis:** set the eviction policy to `noeviction`, or queued jobs can
  disappear. Use the `rediss://` URL when Redis is reached over the internet.
  Avoid plans billed per command: workers poll the queue constantly.

`sslmode=require` encrypts the connection but does not check the server's
certificate. For Redis, the certificate is always checked.

## 2. API

1. Build with the repository root as the context:

   ```bash
   docker build -f infrastructure/docker/Dockerfile.api -t modelbench-api .
   ```

2. Set these variables on the host ([reference](environment-variables.md)):

   | Variable | Value |
   |---|---|
   | `ENVIRONMENT` | `production` |
   | `JWT_SECRET` | output of `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
   | `CORS_ORIGINS` | `["https://your-app.vercel.app"]` |
   | `DATABASE_URL`, `REDIS_URL` | from step 1 |

   With `ENVIRONMENT=production` the API refuses to start if the secret is
   missing or short, debug mode is on, or an origin is not a plain `https://`
   address. It also turns off `/docs` and `/openapi.json`.

3. Apply the migrations before each new version starts:

   ```bash
   docker run --rm --env-file api.env modelbench-api alembic upgrade head
   ```

4. Start the container. It listens on `$PORT` (8000 by default). Use
   `/api/v1/health` as the health check path.

5. Create the first account. There is no public sign-up. The command asks for
   the password, or reads `MODELBENCH_USER_PASSWORD`:

   ```bash
   python -m app.cli create-user --email you@example.com --role admin
   ```

   Run it in the API container (`docker exec -it`, or the host's shell).
   `set-password`, `disable-user` and `enable-user` work the same way.

### Client addresses behind a proxy

Sign-in attempts are limited per address and per account. Behind a proxy the API
only believes `X-Forwarded-For` from the proxies listed in
`FORWARDED_ALLOW_IPS`. Until you set it, all visitors share the proxy's address
and therefore one sign-in limit. Set it to your host's proxy range, never to
`*`, which lets a client invent its address.

## 3. CPU worker

```bash
cp infrastructure/worker.env.example infrastructure/worker.env   # then edit it
docker compose -f infrastructure/compose.worker.yml --profile cpu up -d --build
```

Workers only make outgoing connections; no port has to be opened. Each worker
runs one job at a time, because parallel benchmarks distort each other. For more
throughput, start more workers on separate machines.

`ALLOWED_MODEL_IDS` and `ALLOWED_ENGINE_HOSTS` decide what a worker runs. A job
for anything else fails with an explanation. Code shipped inside a model
repository is never executed.

## 4. GPU worker (optional)

The machine needs:

- an NVIDIA GPU and driver 550 or newer
- Docker with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (on Windows: Docker Desktop with WSL 2, which includes it)

Check that containers see the GPU, then start the worker:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
docker compose -f infrastructure/compose.worker.yml --profile gpu up -d --build
```

The worker refuses to start without CUDA. Once it runs, the Settings page shows
"GPU worker: Connected", and within 30 seconds of stopping it, "Not connected".

An engine goes to the GPU worker when its `device` starts with `cuda`:

```json
{ "name": "my-model-gpu", "engine_type": "transformers",
  "model_path": "owner/model", "device": "cuda" }
```

Add it on the Settings page as an administrator, or send this to
`POST /api/v1/engines`; see [the API documentation](api.md#adding-an-engine).

Add `owner/model` to the worker's `ALLOWED_MODEL_IDS` as well. For a vLLM,
SGLang or llama.cpp server, set `endpoint_url` instead of `model_path`, and list its host in
`ALLOWED_ENGINE_HOSTS`. If the server needs a key, store `env:ENGINE_API_KEY_VLLM`
in `api_key` and set that variable on the worker.

The database and Redis must accept connections from this machine. Allow its
address only, and give it its own database login.

## 5. Frontend on Vercel

1. Import the repository and set **Root Directory** to `frontend`. Vercel
   detects Next.js; keep the default build settings.
2. Add `NEXT_PUBLIC_API_URL` = `https://your-api-host` for Production. The build
   fails without it, or if it is not `https://`. The address is compiled into
   the site, so redeploy after changing it.
3. Deploy, then put the site's exact origin into the API's `CORS_ORIGINS` and
   restart the API.

Preview deployments get a new address each time, which the API does not allow.
Give previews their own API, or do not use them for signed-in pages.

## 6. Verify the deployment

```bash
curl https://your-api-host/api/v1/health
```

`database`, `redis` and `worker` must be `true`. `gpu_worker` is `true` only
while a GPU worker is connected.

Then test the real site against the real API. The smoke tests only read data:

```bash
cd frontend
npx playwright install chromium-headless-shell
E2E_BASE_URL=https://your-app.vercel.app E2E_EMAIL=you@example.com E2E_PASSWORD=... npm run test:smoke
```

They cover sign-in, CORS, every page, the reported GPU state, and sign-out.

## Security notes

- **Session token:** the site keeps the API token in the browser's local storage,
  since the API is on another domain where cookies are often blocked. A script
  injected into the site could read it. React's escaping and the
  Content-Security-Policy reduce that risk; the policy has to allow inline
  scripts because pages are prerendered. To remove the risk, serve the API from
  the same domain and switch to an `HttpOnly` cookie.
- **Ending sessions:** sessions last `JWT_TTL_MINUTES` (12 hours). Disabling a
  user or changing the password ends them at once. Changing `JWT_SECRET` signs
  everyone out. Signing out only removes the token from that browser.
- **Roles:** every signed-in user sees all models and results. Only an `admin`
  can add or disable engines and delete datasets.
- **No separation between users:** any signed-in user can see and cancel the runs of
  others. Give accounts only to people who may do that.
- **Failed sign-ins** are limited per address and per account, so somebody who
  knows an email address can keep its owner from signing in for a while.
- **Upload limits:** the API refuses a request above `MAX_DATASET_REQUEST_BYTES`
  with `413` before reading it. Set a limit at your proxy or host too, a little
  higher (for nginx `client_max_body_size 17m;`), so that large uploads do not
  reach the API at all. This repository does not contain a proxy.
- **Rate limits** are kept in Redis. If Redis is down, sign-in is refused and
  other requests are let through.

## Updating

Apply migrations, deploy the API, then the workers, then the frontend. Stop a
worker while no benchmark is running: a single benchmark that is cut off fails,
and other runs [continue](architecture.md#runs-whose-worker-stopped) on the next worker. Back up the database first; to undo a release, deploy
the previous image and run `alembic downgrade -1` if it added a migration.
