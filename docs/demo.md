# Demo walkthrough

A tour of every part of the app in about ten minutes, without a GPU or a model.

> **The demo uses sample data.** Its engine is `scripts/mock_engine.py`, a small server
> that returns fixed text at a fixed pace. The app measures it like any other server, but
> the numbers say nothing about a real model. Everything it produces is labelled
> **Demo data**. For real measurements see the [technical report](technical-report.md).

## 1. Start

Needs Docker, and Python 3.12 for the script (no packages).

```bash
docker compose -f docker-compose.yml -f infrastructure/compose.demo.yml up --build -d
docker compose exec api python -m app.cli create-user --email you@example.com --role admin
```

The second command asks for a password. Give the same account to the script:

```bash
export MODELBENCH_EMAIL=you@example.com
read -rs MODELBENCH_PASSWORD && export MODELBENCH_PASSWORD
python scripts/run_demo.py
```

PowerShell: `$env:MODELBENCH_EMAIL = "..."` and `$env:MODELBENCH_PASSWORD = "..."`. If you
changed the API's port, set `MODELBENCH_API_URL` as well.

The script starts two benchmarks, a load test, an evaluation and a report through the
public API, and takes about a minute. You can run it again: it reuses the model, engine
and dataset, and adds new runs.

## 2. Tour

Open http://localhost:3000 and sign in.

| Page | What to look at |
|---|---|
| **Overview** | The latest runs with their Demo data label |
| **Benchmarks** | Open a run from the history. Point at the ⓘ next to a metric for its definition |
| **Load Testing** | The demo engine answers four requests at once. Up to concurrency 4 throughput rises; above it, requests wait inside the engine and TTFT rises instead |
| **Performance** | Compare by workload, and read the insights with the limits they crossed |
| **Quality** | One of the four checked answers is wrong on purpose, and "Why is the sky blue?" is unscored because nothing can be checked exactly |
| **Reports** | Open the demo report and download the PDF: the label is on every page and in the file name |
| **Quantization** | Not part of the demo: a server's format is fixed when it starts, so for servers the method is only a label. The [technical report](technical-report.md) has a real comparison |
| **GPU Monitor** | Says that no GPU is detected, unless a GPU worker runs |
| **Settings** | Connected workers, and the engines |

![Load test of the demo engine](screenshots/load-testing.png)

## 3. A first real measurement

This runs a real, tiny model on your CPU. Its text is nonsense, but its timings are real.

1. **Model Registry**: search for `sshleifer/tiny-gpt2` and register it.
2. **Settings**: the engine `tiny-gpt2-cpu` is already there. **Add engine** adds others.
3. **Benchmarks**: choose the model and this engine, and start. The first run downloads the model.

The result has no demo label, and reports refuse to compare it with the demo runs.

## 4. Clean up

`docker compose -f docker-compose.yml -f infrastructure/compose.demo.yml down` stops
everything and keeps the data. Adding `--volumes` also deletes the database and the
downloaded models.
