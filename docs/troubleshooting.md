# Troubleshooting

Start with the health check. It names the part that is missing:

```bash
curl http://localhost:8000/api/v1/health
```

## Starting up

| Symptom | Cause and fix |
|---|---|
| API stops with `Unsafe production configuration` | The message lists each setting to correct. See [deployment](deployment.md#2-api). |
| `relation "users" does not exist` | Migrations have not run: `alembic upgrade head` in `backend/`. Compose does this on its own. |
| `port is already allocated` | Another program uses the port. Set `API_PORT`, `FRONTEND_PORT`, `POSTGRES_PORT` or `REDIS_PORT` in `.env`. |
| `password authentication failed` after changing `POSTGRES_PASSWORD` | PostgreSQL only reads it when the volume is first created. Change the password in the database, or start with a new volume (this deletes the data). |
| `prepared statement ... does not exist` | The database URL points to a pooler in transaction mode. Use the direct URL. |
| `too many connections` | Lower `DB_POOL_SIZE` and `DB_MAX_OVERFLOW`, or run fewer processes. |
| `CERTIFICATE_VERIFY_FAILED` for Redis | The provider uses its own certificate authority. Mount its certificate and point `SSL_CERT_FILE` at it. |

## Site and API

| Symptom | Cause and fix |
|---|---|
| "The API could not be reached" | Open the API's health address in the same browser. If it works there, the browser console shows a CORS or CSP error; see the next two rows. |
| CORS error in the console | `CORS_ORIGINS` must contain the site's exact origin: scheme and host, no trailing slash. `localhost` and `127.0.0.1` are different origins. Restart the API after a change. |
| CSP `connect-src` error | The site was built with another `NEXT_PUBLIC_API_URL`. Correct it and build again. |
| Build fails with `NEXT_PUBLIC_API_URL must be set` | Set it in the Vercel project, or as a build argument for Docker. |
| Everyone is signed out | `JWT_SECRET` changed, or it differs between API instances. |
| `429` on sign-in for everyone at once | All visitors appear as one address. Set `FORWARDED_ALLOW_IPS`; see [deployment](deployment.md#client-addresses-behind-a-proxy). |
| Sign-in returns `503` | Redis is down. Sign-in is refused while attempts cannot be counted. |
| `413` when uploading a dataset | The request exceeds `MAX_DATASET_REQUEST_BYTES`, or the host's proxy has a lower limit. |

## Jobs

| Symptom | Cause and fix |
|---|---|
| Job stays "queued" | No worker is connected, or it is busy with another job. Check `worker` in the health response and the worker's log. |
| `This engine needs a GPU worker, and none is connected` | Start one: [GPU worker](deployment.md#4-gpu-worker-optional). |
| `... is not in this worker's ALLOWED_MODEL_IDS` or `ALLOWED_ENGINE_HOSTS` | Add it to that worker's settings, if you trust it, and restart the worker. |
| `The job queue is not reachable` | Redis is down. Nothing was started. Check `redis` in the health response. |
| `ImportError` or a C compiler error with INT8 or INT4 | `bitsandbytes` needs the versions in `workers/requirements-transformers.txt` and a C compiler. The GPU image has both. |
| `The worker stopped before this run finished` | The worker was stopped, restarted or killed, often for lack of memory. A single benchmark cannot be continued; use **Run again**. |
| `The worker stopped 3 times before this run finished` | The run itself probably stops the worker, for example by using up its memory. Check the worker's log before you repeat it. |
| A run whose worker stopped still says "running" | A connected worker continues or fails it within about two minutes. Without a worker it waits; you can cancel it. See [architecture](architecture.md#runs-whose-worker-stopped). |
| First run is slow | The model is being downloaded. It is kept in the `models` volume. |
| vLLM on the same machine is not reachable from the worker | Inside a container, `localhost` is the container. Use `http://host.docker.internal:PORT/v1`. |

## GPU worker

| Symptom | Cause and fix |
|---|---|
| `GPU worker refused to start: CUDA is not available` | The container has no GPU access. `docker run --rm --gpus all ubuntu nvidia-smi` must work first; if not, fix the driver or the NVIDIA Container Toolkit. |
| `could not select device driver "nvidia"` | The NVIDIA Container Toolkit is not installed, or Docker was not restarted afterwards. |
| `CUDA out of memory` | The model does not fit. Use a smaller model or a quantized format, and close other programs that use the GPU. |
| GPU page says no GPU although the worker runs | Readings older than a minute do not count. Check the worker's log for `Worker report failed`. |

## Windows

- Celery's default process pool does not work on Windows. Outside Docker, start
  the worker with `--pool=solo`.
- If `localhost` connections take about two seconds, use `127.0.0.1` in
  `DATABASE_URL` and `REDIS_URL`: Windows tries IPv6 first.
