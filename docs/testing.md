# Tests against real hardware and servers

The normal suites (see [installation](installation.md)) simulate GPUs, vLLM and
SGLang, so they run anywhere and in CI. The files in `workers/integration` do
not simulate anything. Run them after changing an engine adapter, GPU
monitoring or run recovery, and before relying on a new engine version.

All commands start in the repository root, in a POSIX shell. In Git Bash on
Windows, set `MSYS_NO_PATHCONV=1` first and use `$(pwd -W)` instead of `$PWD`.

## GPU worker

Needs an NVIDIA GPU with about 3 GB of free memory and the
[NVIDIA Container Toolkit](deployment.md#4-gpu-worker-optional).

```bash
docker build -f infrastructure/docker/Dockerfile.worker-gpu -t modelbench-worker-gpu .
docker run --rm --gpus all -v "$PWD/workers:/src:ro" -v modelbench-test-models:/models \
  -e DATABASE_URL=postgresql://unused:unused@localhost/unused \
  modelbench-worker-gpu sh -c 'cp -r /src/app /src/tests /src/integration /src/pyproject.toml /tmp/ &&
    cd /tmp && pip install -q --user pytest pytest-asyncio &&
    python -m pytest integration/test_gpu.py -rs'
```

It covers NVML readings under load, loading and unloading, INT8 and INT4, a model
that cannot be loaded, running out of memory, interruption and freed memory.

## vLLM and SGLang

Start a server with a small model. Use a throwaway key; it is only for this test.

```bash
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8001:8000 vllm/vllm-openai:latest \
  --model Qwen/Qwen2.5-0.5B-Instruct --max-model-len 2048 \
  --gpu-memory-utilization 0.6 --api-key test-key

docker run --rm --gpus all --ipc=host -p 127.0.0.1:30000:30000 lmsysorg/sglang:latest \
  python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 0.0.0.0 --port 30000 --context-length 2048 --mem-fraction-static 0.6 \
  --api-key test-key
```

Then, in `workers`, with either or both:

```bash
VLLM_URL=http://127.0.0.1:8001/v1 VLLM_API_KEY=test-key \
SGLANG_URL=http://127.0.0.1:30000 SGLANG_API_KEY=test-key \
  python -m pytest integration/test_real_servers.py -rs
```

## Worker crash

Kills a real worker in the middle of a run and checks that another one continues
it. Needs PostgreSQL with all migrations and Redis. **It empties the Redis
database**, so give it one of its own. CI runs it too.

```bash
DATABASE_URL=postgresql://... REDIS_URL=redis://127.0.0.1:6379/9 \
  python -m pytest integration/test_worker_crash.py
```

## Last results

Run on 30 December 2026, on Windows 11 with Docker Desktop.

| Suite | Setup | Result |
|---|---|---|
| GPU worker | RTX 3050 Laptop, 4 GB, driver 566.36, the project's GPU image | 10 of 10 passed |
| SGLang | 0.5.5 on the same GPU, Qwen2.5-0.5B-Instruct, `--attention-backend triton`, `--disable-cuda-graph` | 10 of 10 passed |
| vLLM | 0.36.0 **on the CPU**, Qwen2.5-0.5B-Instruct | 10 of 10 passed |
| Worker crash | Linux container and Windows | 3 of 3 passed |

Not tested: vLLM on a GPU, AWQ and GPTQ, several GPUs, models larger than 0.5B,
and long runs. The commands above use the public server images; the results come
from the versions in the table.
