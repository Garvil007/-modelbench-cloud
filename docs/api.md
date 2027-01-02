# API

Base address: `/api/v1`. Outside production, the API serves interactive documentation
at `/docs` and the schema at `/openapi.json`. This page is the overview.

## Conventions

```json
{ "success": true, "data": {}, "error": null }
```

- `error` is a readable message, `data` is `null` on an error.
- Every endpoint except `/health` and `/auth/login` needs `Authorization: Bearer <token>`.
- Lists take `skip` and `limit`.
- Starting a run returns at once with its `id` and the status `queued`. Ask for the
  run again until the status is `completed`, `failed` or `cancelled`.

| Status | Meaning |
|---|---|
| 401, 403 | Not signed in; administrators only |
| 404, 409, 422 | Not found; conflict, such as a name in use; invalid input |
| 413, 429 | Request too large; too many requests, see `Retry-After` |
| 503 | A part is missing: no GPU worker, or the queue or database cannot be reached. Nothing was started |

## Example

```bash
API=http://localhost:8000/api/v1
TOKEN=$(curl -s $API/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"you@example.com","password":"..."}' | jq -r .data.access_token)

curl -s $API/benchmarks -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model_id":"...","inference_engine_id":"...","input_tokens":128,
       "output_tokens":64,"num_requests":20,"concurrency":1}'
```

[`scripts/api_client.py`](../scripts/api_client.py) is a small Python client.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | State of database, Redis, CPU worker and GPU worker |
| `POST /auth/login`, `GET /auth/me` | Sign in; the current user |
| `GET, POST /models`, `GET /models/{id}` | Model registry |
| `POST /models/from-huggingface` | Register a model with its metadata from the Hub |
| `GET /huggingface/models`, `GET /huggingface/models/{hf_id}` | Search the Hub |
| `GET, POST /engines`, `GET, DELETE /engines/{id}` | Engines. Adding and disabling: administrators |
| `GET /engines/{id}/health` | What the worker says about the engine |
| `POST /inference/generate` | One request, for the Playground |
| `GET, POST /benchmarks`, `GET /benchmarks/{id}` | Benchmark runs. `?status=` filters |
| `GET /benchmarks/{id}/results`, `POST /benchmarks/{id}/cancel` | Results; cancel |
| `GET /speculative-decoding/capabilities`, `POST /speculative-decoding/validate` | What an engine can do; checks settings without starting anything |
| `POST /speculative-decoding/engines/{id}/detect` | What a running server reports |
| `GET, POST /load-tests`, `GET /load-tests/{id}` | Load tests. Also `/results` and `/cancel` |
| `GET /load-tests/concurrency-options` | Suggested concurrency levels |
| `GET, POST /quantization-comparisons`, `GET /quantization-comparisons/{id}` | Quantization comparisons. Also `/results` and `/cancel` |
| `GET /quantization-comparisons/supported-configs` | Which methods an engine supports |
| `GET, POST /evaluation-datasets`, `GET, DELETE /evaluation-datasets/{id}` | Datasets. Also `/examples`. Deleting: administrators |
| `GET, POST /evaluations`, `GET /evaluations/{id}` | Quality evaluations. Also `/responses` and `/cancel` |
| `GET /evaluations/{id}/comparison` | Comparison with the baseline. Also `/examples` |
| `GET /analytics/runs`, `POST /analytics/compare` | [Performance analytics](performance-analytics.md) |
| `GET, POST /reports`, `GET /reports/{id}`, `GET /reports/{id}/download` | [Reports](benchmark-reports.md) |
| `GET /gpu/status`, `GET /gpu/devices` | GPU monitoring. Also `/devices/{id}/snapshot`, `/cpu/snapshot` and `/jobs/{id}/usage` |

## Speculative decoding

Add this to `POST /benchmarks`. The server has to run it already;
[the guide](advanced-features/speculative-decoding.md) explains the fields.

```json
{ "speculative_decoding": { "enabled": true, "method": "eagle3",
  "draft_model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", "num_speculative_tokens": 3 } }
```

## Adding an engine

In the app: **Settings → Add engine**. Through the API, as an administrator:

```json
{ "name": "qwen-0.5b-gpu", "engine_type": "transformers",
  "model_path": "Qwen/Qwen2.5-0.5B-Instruct", "device": "cuda" }
```

```json
{ "name": "my-vllm", "engine_type": "vllm", "endpoint_url": "http://gpu-host:8000/v1",
  "api_key": "env:ENGINE_API_KEY_VLLM" }
```

- `api_key` names a variable on the worker. The API refuses a real key.
- An SGLang address has no `/v1`; the worker uses SGLang's own API. For `llamacpp` both forms work.
- The model must be in the worker's `ALLOWED_MODEL_IDS`, or the host in its
  `ALLOWED_ENGINE_HOSTS`.
- `DELETE` disables an engine. Its runs and reports stay.
