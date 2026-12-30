/** Short definitions. The full ones are in docs/methodology.md. */
export const METRIC_HELP = {
  throughput:
    "Output tokens of all successful requests, divided by the time the whole run took.",
  totalThroughput: "Input and output tokens, divided by the time the whole run took.",
  requests: "Successful requests, divided by the time the whole run took.",
  latency:
    "Time from sending a request to its last token. It does not include waiting for a free slot.",
  ttft: "Time to first token: from sending a request to the first piece of text.",
  queueWait:
    "Time a request waited for a free slot because of the concurrency limit. Not part of latency.",
  errorRate: "Requests that failed or timed out, as a share of all requests.",
  percentile:
    "P95 means 95% of the requests were at least this fast. In short runs the high percentiles are the slowest request.",
  loadTime:
    "Time to read the cached model from disk and put it on the device. It does not include the download.",
  peakMemory:
    "Highest GPU memory PyTorch allocated while loading the model and running it.",
  quickQuality:
    "Share of a few fixed questions answered correctly. A quick check for damage, not a quality benchmark.",
} as const;
