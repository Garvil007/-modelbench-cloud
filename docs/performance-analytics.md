# Performance analytics

The **Performance** page compares completed benchmark runs, including the runs
created by load tests and quantization comparisons.

## Using it

1. Narrow the runs with the filters. Tick runs under **Choose runs to compare** to
   use only those; otherwise every matching run is used.
2. Pick what to **compare by**: model, inference engine, quantization, hardware or workload.
3. Read the insights, then the tabs: Trends, Compare, Scaling, Quantization, Quality.

A line in a trend joins runs only when model, engine, quantization, hardware,
workload and concurrency all match. The Compare tab shows medians and warns when
the groups also differ in something else.

## Where the numbers come from

A metric that was not measured is null, shown as "—", and never counted as zero.

| Value | Source |
|---|---|
| Hardware | The run's GPU or hardware label, otherwise what the worker recorded. For a server without a label it is "Not recorded" |
| Decoding | "Standard", or the speculative settings the run was started with, marked if the worker saved no proof. A comparison warns if the groups differ in this, or if one group mixes them, and charts never join them |
| GPU memory | Peak of the GPU monitoring samples taken while requests were measured (whole device). Without samples, the model process's own reading. Empty for CPU runs |
| GPU utilization | Average of the same samples |
| Process RAM | The worker process, for engines that run inside it |
| Time per output token | (average latency − average TTFT) / (output tokens per request − 1). Token counts come from the engine, or are estimated if it reports none |
| Quality | The quantization quick check of the same run, or the latest evaluation pass rate for the same model, engine and quantization |

GPU monitoring samples are deleted after a day by default, so the worker saves their
summary with each result. Runs finished before this was added have no summary and
show no GPU memory percentage or utilization. Samples are taken every few seconds,
so a very short run may have none.

For servers, GPU numbers are saved only when the endpoint is on the
worker's own machine (`localhost`, `127.0.0.1`, `::1` or `host.docker.internal`).
The worker can't see the GPU of any other server.

Runs on the local Transformers engine from before 2026-12-28 counted the prompt as
output: their TTFT is far too low, and their throughput and token counts are too
high. Rerun them instead of comparing them with newer runs.

GPU samples are linked to whichever benchmark was running at the time, so
running several benchmarks at once makes those numbers unreliable.

## Insight rules

Each insight shows the measured value, the limit it crossed and the runs involved.
The limits are rules of thumb for interactive use, set as constants at the top of
`backend/app/services/performance_insights.py`.

| Rule | Triggers when |
|---|---|
| GPU memory | Peak use is at least 85% of the device (critical at 95%) |
| Queue wait | The average wait is at least 100 ms and at least as long as the average latency |
| Time to first token | P95 is at least 1 s (critical at 3 s). Compared with the lowest concurrency on the same workload to tell queueing (2x or more) from prompt processing (1.25x or less) |
| Generation speed | At least 100 ms per output token. The advice depends on measured GPU utilization |
| Errors under load | The error rate rises at least 5 points above the lowest concurrency, with 2 or more failures (critical at a 25% error rate) |
| Error rate | At least 5% with 2 or more failures, when concurrency doesn't explain it |
| Concurrency scaling | Higher concurrency adds under 10% throughput while P95 latency grows 25% or more |

**What was checked** lists the rules that had no data, so a missing measurement
isn't mistaken for a good result.

A benchmark submits all its requests at once, so queue wait describes how a burst
is absorbed, not waiting under steady traffic. TTFT doesn't include it.

## API

- `GET /api/v1/analytics/runs?days=90&limit=500`: the latest completed runs, oldest first.
- `POST /api/v1/analytics/compare` with `{"run_ids": [...], "group_by": "engine"}`:
  group summaries, comparability warnings, insights and the list of checks. Read-only.
