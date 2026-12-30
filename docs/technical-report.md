# Technical report: a 0.5B model on a laptop GPU

Measured on 29 December 2026 with ModelBench Cloud 1.0. Every number comes from
[`experiments/rtx3050-laptop.json`](experiments/rtx3050-laptop.json), the unedited API
responses with every request and answer. No demo data is used here.

## Summary

- **Quantization saved memory and cost speed here.** Compared with FP16, INT4 used 51%
  less peak GPU memory with 18% lower throughput. INT8 used 36% less and was 4.7 times
  slower.
- **More concurrency made everything worse.** Throughput fell from 17.6 to 7.6 tokens/s
  between 1 and 8 parallel requests. The Transformers engine does not batch.
- **The GPU was not the limit.** It was busy about a third of the time, while the worker
  used one full CPU core.
- **Identical runs differed by up to 11%.** Smaller differences below should be ignored.
- **FP32 and FP16 gave the same 24 answers**, INT8 changed 11 of them and INT4 16.

## Setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB, driver 566.36 |
| CPU, memory | AMD Ryzen 7 5800H, 16 GB; 7.5 GB available to Docker |
| System | Windows 11, Docker Desktop on WSL 2, on mains power |
| Software | Python 3.12, PyTorch 2.6.0, Transformers 4.57.1, bitsandbytes 0.48.1, accelerate 1.10.1 |
| Model | Qwen/Qwen2.5-0.5B-Instruct, with its chat template |
| Workload | "General" prompt, 144 input tokens, exactly 64 output tokens in every request, temperature 0 |

The metrics are defined in [methodology.md](methodology.md). No request failed in any run.

To repeat it with a connected GPU worker (about 25 minutes on this machine):

```bash
docker compose -f docker-compose.yml -f infrastructure/compose.demo.yml --profile gpu up --build -d
python scripts/run_experiments.py --output docs/experiments/my-machine.json
```

The script needs `MODELBENCH_EMAIL` and `MODELBENCH_PASSWORD`; see [demo.md](demo.md#1-start).

## 1. How much do identical runs differ?

FP16 on the GPU, 20 requests, one at a time, three times in a row:

| Run | Output tokens/s | Average latency | P95 latency | Average TTFT |
|---|---|---|---|---|
| 1 | 16.4 | 3.91 s | 5.15 s | 71 ms |
| 2 | 18.1 | 3.53 s | 3.81 s | 71 ms |
| 3 | 17.3 | 3.70 s | 4.05 s | 64 ms |

Throughput of the fastest run is 11% above the slowest, and P95 latency differs by 35%.
Nothing was changed between the runs. A single comparison on this laptop can only show
differences clearly larger than that.

## 2. Quantization

10 requests per format, one at a time, in this order. The quick check asks five questions.

| Format | Output tokens/s | P95 latency | Average TTFT | Load time | Peak GPU memory | Quick check |
|---|---|---|---|---|---|---|
| FP32 | 13.9 | 4.90 s | 101 ms | 4.2 s | 1907 MB | 5/5 |
| FP16 (baseline) | 16.6 | 4.41 s | 66 ms | 1.8 s | 966 MB | 5/5 |
| BF16 | 16.9 | 4.18 s | 65 ms | 1.3 s | 966 MB | 5/5 |
| INT8 | 3.5 | 18.57 s | 354 ms | 6.4 s | 621 MB | 5/5 |
| INT4 | 13.5 | 5.11 s | 105 ms | 3.6 s | 474 MB | 4/5 |

- FP16 and BF16 cannot be told apart: 2% is far below the variation between runs.
- INT8 being much slower is far beyond the variation. bitsandbytes does extra work in
  every layer, which weighs heavily in a model this small. This was not profiled.
- FP32 and INT4 were 16% and 18% slower than FP16. That is more than the variation seen
  in section 1, but each was measured once.
- All formats load the same 0.93 GB checkpoint and convert it while loading. The saving is
  in GPU memory, not on disk.
- Load times are single values. FP32 ran first and may have read more from disk.

This says nothing about larger models, other GPUs, or formats with kernels of their own
such as AWQ and GPTQ.

![Quantization comparison](screenshots/quantization.png)

## 3. Concurrency

FP16 on the GPU, 16 requests per level:

| Concurrency | Output tokens/s | Average latency | P95 latency | Average TTFT | GPU busy | Worker CPU |
|---|---|---|---|---|---|---|
| 1 | 17.6 | 3.6 s | 4.1 s | 64 ms | 36% | 100% |
| 2 | 14.7 | 8.7 s | 9.5 s | 138 ms | 36% | 150% |
| 4 | 11.7 | 21.8 s | 22.3 s | 355 ms | 34% | 206% |
| 8 | 7.6 | 66.9 s | 67.7 s | 1063 ms | 25% | 205% |

100% CPU is one core. At concurrency 8 a request took 18 times as long as alone, and the
whole run delivered less than half the tokens per second.

Each request runs `generate()` in its own Python thread, without batching. Python runs one
thread at a time, so the threads compete to prepare the next step while the GPU waits.
The rising CPU use and falling GPU use fit this explanation, but it was not profiled.

A serving engine with continuous batching is built for this case. vLLM and SGLang were
**not** measured, so this report makes no claim about how much they would gain.

## 4. GPU and CPU

One request at a time. The CPU run used FP32, 10 requests; the GPU numbers are the range
of the three FP16 runs in section 1.

| | Output tokens/s | Average latency | Average TTFT |
|---|---|---|---|
| RTX 3050, FP16 | 16.4 to 18.1 | 3.5 to 3.9 s | 64 to 71 ms |
| Ryzen 7 5800H, FP32 | 5.6 | 11.5 s | 824 ms |

The GPU delivered about three times the throughput. TTFT, which is mostly processing the
prompt, was about 12 times shorter. The number formats differ, because each is the
engine's default for its device.

## 5. Answers

24 short questions with one expected answer
([dataset](../scripts/data/basic_knowledge.jsonl)), temperature 0, up to 32 tokens.

| Format | Exact match | Right answer, read by hand | Answers identical to FP16 |
|---|---|---|---|
| FP32 | 8 | 20 | 24 |
| FP16 | 8 | 20 | 24 |
| INT8 | 9 | 20 | 13 |
| INT4 | 5 | 19 | 8 |

- **Exact match mostly measures whether the model follows "one word only" here.** "The
  result of dividing 144 by 12 is 12." fails. The third column counts answers that
  contain the right answer without contradicting it. It is one reader's judgement; all
  answers are in the raw file.
- INT4 followed the format less often. It also made mistakes FP16 did not make: it called
  Jupiter the planet closest to the Sun and did not answer 17 + 25. It got one subtraction
  right that FP16 got wrong.
- All formats said that blue and yellow do not make green and that 1 kg of iron is heavier
  than 2 kg of cotton.
- With 24 questions, one answer is 4 percentage points. The set can show severe damage. It
  cannot rank formats.

## Limits of this report

- One small model, one laptop, one day, one engine, one prompt.
- Only the FP16 benchmark was repeated. The other rows are single runs, always in the same
  order, and the laptop was at 73 °C before the first run.
- 10 to 20 requests per run: P95 is the slowest or second slowest request.
- Programs of the desktop were running. The system ran out of free memory during the first
  CPU run. That run was cancelled, the GPU worker was stopped, and the CPU run was
  repeated with 1.6 GB of free memory. The GPU runs had finished before.
- GPU utilization is sampled every five seconds.
- Docker on WSL 2 may add overhead. The same machine under Linux was not measured.
