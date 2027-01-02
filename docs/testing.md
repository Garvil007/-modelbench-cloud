# Tests against real hardware and servers

The normal suites (see [installation](installation.md)) simulate GPUs, vLLM,
SGLang and llama.cpp, so they run anywhere and in CI. The files in `workers/integration` do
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

## vLLM, SGLang and llama.cpp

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

For AWQ, start vLLM with `--model Qwen/Qwen2.5-0.5B-Instruct-AWQ` and set
`VLLM_QUANTIZATION=awq` for the tests.

For GGUF, put at least two files of one model into a directory and start llama.cpp without
naming a model:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF --local-dir gguf \
  --include "*q8_0.gguf" "*q4_k_m.gguf"
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD/gguf:/models:ro" \
  ghcr.io/ggml-org/llama.cpp:server-cuda --models-dir /models --models-max 1 \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 4 --host 0.0.0.0 --api-key test-key
```

Then, in `workers`, with any of them:

```bash
VLLM_URL=http://127.0.0.1:8001/v1 VLLM_API_KEY=test-key \
SGLANG_URL=http://127.0.0.1:30000 SGLANG_API_KEY=test-key \
LLAMACPP_URL=http://127.0.0.1:8080 LLAMACPP_API_KEY=test-key LLAMACPP_QUANTIZATION=q4_k_m \
  python -m pytest integration/test_real_servers.py -rs
```

For speculative decoding, start vLLM with a draft model:

```bash
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8001:8000 -e VLLM_SERVER_DEV_MODE=1 \
  vllm/vllm-openai:latest --model Qwen/Qwen2.5-0.5B-Instruct --max-model-len 2048 \
  --gpu-memory-utilization 0.6 --api-key test-key --speculative-config \
  '{"method":"draft_model","model":"Qwen/Qwen2.5-0.5B","num_speculative_tokens":3}'

VLLM_URL=http://127.0.0.1:8001/v1 VLLM_API_KEY=test-key VLLM_DRAFT_MODEL=Qwen/Qwen2.5-0.5B \
  python -m pytest integration/test_speculative_server.py -rs
```

Run it again without `VLLM_SERVER_DEV_MODE`, and against a standard server without
`VLLM_DRAFT_MODEL`: each covers other tests. The development mode opens endpoints that control
the server, so keep the port on 127.0.0.1.

## Worker crash

Kills a real worker in the middle of a run and checks that another one continues
it. Needs PostgreSQL with all migrations and Redis. **It empties the Redis
database**, so give it one of its own. CI runs it too.

```bash
DATABASE_URL=postgresql://... REDIS_URL=redis://127.0.0.1:6379/9 \
  python -m pytest integration/test_worker_crash.py
```

## Last results

Run from 30 December 2026 to 1 January 2027, on Windows 11 with Docker Desktop.

| Suite | Setup | Result |
|---|---|---|
| GPU worker | RTX 3050 Laptop, 4 GB, driver 566.36, the project's GPU image | 10 of 10 passed |
| SGLang | 0.5.5 on the same GPU, Qwen2.5-0.5B-Instruct, `--attention-backend triton`, `--disable-cuda-graph` | 10 of 10 passed |
| vLLM | 0.36.0 **on the CPU**, Qwen2.5-0.5B-Instruct | 10 of 10 passed |
| vLLM with AWQ | 0.10.2 (Transformers 4.56.2) on the same GPU, Qwen2.5-0.5B-Instruct-AWQ | 11 of 11 passed |
| llama.cpp with GGUF | build 13810 on the same GPU and on the CPU, Qwen2.5-0.5B-Instruct as FP16, Q8_0, Q4_K_M and Q2_K | 12 of 12 passed |
| vLLM with a draft model | 0.36.0 **on the CPU**, Qwen2.5-0.5B-Instruct cut to 6 layers, Qwen2.5-0.5B cut to 3 as draft | 5 of 6 passed, over three servers; **the one that measures was not completed** |
| Worker crash | Linux container and Windows | 3 of 3 passed |

GGUF and AWQ also ran as quantization comparisons through the API and a worker. The speeds
of the same GGUF file differed by up to a half between two runs on this laptop, so its
numbers do not rank the formats.

The llama.cpp image asks for a driver with CUDA 12.8. With driver 566.36 (CUDA 12.7) it
started only with `-e NVIDIA_DISABLE_REQUIRE=1`; updating the driver is the better way.

With a draft model, vLLM on the CPU compiles its sampling kernels before the first token. One of
them took over eight minutes and more memory than this laptop could spare, so no token was generated.
The answers of the uncut models were also read correctly.

Not tested: a benchmark with speculative decoding, SGLang with speculative decoding, GPTQ, AWQ in
SGLang, Q6_K, Q5_K_M and Q3_K_M files, GGUF models split into several files, several GPUs, models larger than 0.5B, and long runs. The commands above use the public server images; the results come
from the versions in the table.
