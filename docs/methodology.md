# Benchmark methodology

What a run does, how each number is calculated, and what it cannot tell you.
Quality evaluation has [its own page](quality-evaluation.md).

## What a benchmark run does

1. The API saves the run and puts it in a queue. Engines on a CUDA device use the
   GPU worker's queue, all others the CPU worker's.
2. The worker loads the engine. For Transformers it first makes sure the model is
   downloaded, so that the download is not part of the load time.
3. One request is sent and thrown away, to warm up.
4. The worker sends the configured number of requests, all with the same prompt. At
   most `concurrency` of them run at the same time. The rest wait for a free slot.
5. Every response is streamed. The worker notes when the request was sent, when the
   first text arrived and when the response ended.
6. The timings of each request and the calculated metrics are saved together.

This is a *closed* workload: a new request starts when a slot is free. It does not
imitate users who arrive at random times.

**Prompt.** The prompt repeats a short passage of the chosen type (general, coding,
summarization) up to about the requested length. The length is estimated from words.
The exact number of input tokens is reported afterwards if the engine reports it.
For vLLM and llama.cpp, and for Transformers models that have one, the model's chat template is added
around it and counts as input. SGLang gets the plain text.

**Output length.** `max_output_tokens` is a limit. A model may stop earlier, so two
models can produce different amounts of text for the same workload. Compare output
tokens before you compare latencies.

**Load test.** The same benchmark is run once per concurrency level, lowest first,
with the same number of requests at each level.

**Quantization comparison.** The same benchmark is run once per method. The engine is
loaded again for each one.

## Metric definitions

Failed requests count in the error rate only. All other metrics use the successful
requests. A metric that was not measured is empty, never zero.

| Metric | Definition |
|---|---|
| Latency | From sending a request to the end of its response. Waiting for a free slot is not included |
| Time to first token (TTFT) | From sending a request to the first piece of text |
| Queue wait | From the start of the run until the request got a free slot |
| Time per output token | (average latency − average TTFT) / (output tokens per request − 1) |
| Output throughput | Output tokens of all successful requests / duration of the measured part |
| Total throughput | Input and output tokens / the same duration |
| Requests per second | Successful requests / the same duration |
| Error rate | Failed requests / all requests |
| P50, P90, P95, P99 | Nearest rank: sort the values and take number ⌈p × n⌉. It is always a value that was measured |
| Load time | Reading the downloaded model from disk and placing it on the device |
| Peak GPU memory | Quantization: the most memory PyTorch allocated during loading and running. Elsewhere, what GPU monitoring saw for the whole device, if there are samples |
| Checkpoint size | Size of the downloaded weight files. INT8 and INT4 are applied while loading, so it does not change |
| Quick check | Share of five fixed questions with the expected word in the answer. It shows severe damage only |

**Small samples.** With 20 requests, P95 is the second slowest and P99 the slowest
request. High percentiles need hundreds of requests to be stable.

**Token counts.** The engine's own tokenizer counts are used when it reports them.
Otherwise the count is estimated from words, which can be far off, and the result
says so. Throughput has the same accuracy as the token counts.

## What can make a comparison unfair

- **Other programs** on the same machine. Close them, and run one job at a time. Each
  worker takes one job at a time by itself.
- **Heat and power limits**, mostly on laptops. Later runs can be slower than earlier
  ones. Repeat a run to see how much the numbers move.
- **One run is one sample.** Reports treat changes under 5% as similar, but the
  difference between two identical runs can be larger than that on some machines.
- **Different hardware or engine versions.** They are recorded with the run.
- **Prompt caching.** A run repeats one prompt, and servers keep what they computed for it
  unless that is turned off. Their time to first token is therefore lower than for new
  prompts, and not comparable with Transformers, which computes the prompt each time.
- **Batching.** vLLM, SGLang and llama.cpp batch requests that arrive together. The Transformers
  engine here runs each request in its own thread without batching, so they compete for
  the same device. It shows how a plain `generate()` call behaves, not a serving engine.
- **Text streaming.** The Transformers engine passes text on in whole words. Its TTFT is
  therefore the time to the first complete word, which can be more than one token.
- **The network** between the worker and a remote server is part of latency and TTFT.

## Demo data

Runs on an engine marked `is_demo` are labelled in the app, in reports and in exports.
A report never compares them with real runs. The app cannot detect a mock server by itself.
