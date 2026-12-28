# Benchmark reports

A report freezes the configuration and results of one completed benchmark job.
Later changes to the model, engine or evaluations do not change it. Deleting the
job or its model deletes its reports.

Generate reports on the **Reports** page or through the API:

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/reports` | Generate a report: `job_id`, optional `baseline_job_id` and `title` |
| `GET /api/v1/reports` | History. Filters: `search`, `engine_type`, `quantization`, `is_demo`, `days`, `skip`, `limit` |
| `GET /api/v1/reports/{id}` | One report, ready for display |
| `GET /api/v1/reports/{id}/download?format=pdf\|json\|csv` | Download |

## Formats

- **PDF**: the formatted report. It uses the built-in PDF fonts, so characters
  outside Western European alphabets are printed as `?`. JSON keeps them.
- **JSON**: the full benchmark configuration, every metric, the baseline
  comparison and the individual requests. A metric that was not measured is `null`.
- **CSV**: one table. `record_type` says what a row holds:
  - `request`: one measured request (timings, tokens, error type).
  - `aggregate`: one metric in `metric`, `value` and `unit`. An empty value means
    not measured.
  - `unpaired_sample`: one timing from a run made before requests were recorded
    individually. Latency and TTFT were stored as separately sorted lists, so
    these rows cannot be matched to each other.

Reports never contain the engine's endpoint URL, its API key or the text of engine
errors. They do contain the engine's configured model path, which can be a local path.

## Demo data

A run counts as demo data when `is_demo` is set on the benchmark job or on its
inference engine. Set it on every engine that points at a mock server, and on every
job whose results were inserted by a script:

```sql
UPDATE inference_engines SET is_demo = true WHERE name = 'my-mock-server';
```

`POST /api/v1/benchmarks` also accepts `is_demo`. The app cannot detect made-up
numbers by itself: an unmarked run is reported as measured. Marking a run later also
labels the reports that already use it, including as the baseline. Files downloaded
before that keep their old content.

Demo reports carry a label on the page, on every PDF page, in the JSON
(`data_source`, `notice`), on every CSV row (`data_source`) and in the file name
(`DEMO-…`). A report never compares demo data with real measurements.

## Baseline

Choose any other completed run as the baseline. Without a choice, a run from a
quantization comparison is compared with that comparison's baseline, and other runs
have no comparison. Changes within 5% count as similar. Each side is a single run, and
the report lists the settings that differ between them.

GPU memory is compared only when both runs measured it in the same way, and quality
only on the same dataset.

## Older runs

Reports on runs from before per-request recording say so. For local Transformers runs
of that age, the report also warns that TTFT may be too low and throughput too high,
because the echoed prompt was timed as output.
