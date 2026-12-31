# Quality evaluation

Runs one model and inference configuration over a fixed dataset, saves every
response, scores it, and compares the run with a baseline run on the same
dataset. Use it to see what changed when you switch engine or quantization.

## Workflow

1. Add a dataset on the **Quality Evaluation** page (upload, paste, or load the sample).
2. Run it with your reference configuration, for example FP16.
3. Run it again with the configuration under test, choosing the first run as the baseline.
4. Read the regression summary, then the side-by-side responses and failed examples.

Existing installs need `alembic upgrade head` in `backend/`, updated
`requirements.txt` packages in `backend/` and `workers/`, and a worker restart.

## Dataset format

JSONL: one JSON object per line, up to 2,000 examples and 5 million characters.

| Field | Required | Used for |
|---|---|---|
| `prompt` | yes | Sent to the model |
| `expected_output` | no | Exact match. Also the similarity reference if there is no `reference_answer` |
| `reference_answer` | no | ROUGE-L and semantic similarity |
| `metadata` | no | Any object. Two keys have meaning, below |

- `metadata.response_format: "json"` checks that the response is valid JSON.
- `metadata.json_schema` also validates it against that JSON Schema (draft 2020-12).
- With either, `expected_output` must itself be valid JSON.

```json
{"prompt": "What is 17 + 25? Only the number.", "expected_output": "42"}
{"prompt": "Why is the sky blue?", "reference_answer": "Air scatters blue light most."}
{"prompt": "Return Maria, 34, as JSON.", "metadata": {"json_schema": {"type": "object", "required": ["name", "age"]}}}
```

Unknown top-level fields are rejected, so a typo can't silently turn a metric off.
Datasets can't be edited after saving; save a changed version under a new name.
The SHA-256 covers the parsed content and order, not the file's formatting, so the
same dataset has the same hash in any database.

## Metrics

A metric that doesn't apply to an example is left empty, never counted as zero.
Every average is shown with the number of examples behind it.

| Metric | Definition | What it can't tell you |
|---|---|---|
| Exact match | Equal after normalizing Unicode (NFC), case, whitespace, enclosing quotes and a trailing period. JSON examples are compared by value | A correct answer with extra words fails |
| Valid structure | The whole response parses as JSON and fits the schema. JSON inside prose or a code fence is invalid | Whether the values are right |
| ROUGE-L | F1 of the longest common word sequence. Casefolded Unicode words, no stemming, so values can differ slightly from the `rouge-score` package | A correct paraphrase scores low. Unsuitable for languages written without spaces |
| Semantic similarity | Cosine similarity of embeddings of the response and reference. An empty response scores 0 | **Correctness**, see below |
| Consistency | Mean pairwise ROUGE-L between repeated samples of a prompt (2 to 5). Failed repeats are skipped | A model can be consistently wrong |
| Output length | Characters, words, and tokens reported by the engine | Longer isn't better |
| Latency | Full response time, one request at a time, after a discarded warm-up. Includes any retries | Behavior under load; use Load Testing |

### Semantic similarity is not correctness

The default model scores these two sentences **0.997**, although one is false:

> The sky is blue because air scatters blue light more than red.
> The sky is blue because air scatters red light more than blue.

The default model is trained on English and only reads the start of long texts.
If it can't be loaded, the metric is left empty and the run says why.

### Pass and fail

An example fails if its response is empty, misses the exact match, or has an
invalid structure. It passes if at least one of the last two checks applies and
all succeed. With neither, it is **unscored**, which doesn't mean correct.
Generation errors are counted separately. Similarity, consistency and judge
scores never affect the outcome.

## Comparing with a baseline

Runs must use the same dataset, and each metric uses only the examples measured
in both.

- **Verdict**: counts examples that flipped between pass and fail and applies an
  exact two-sided sign test (McNemar's test), with p < 0.05 needed to report a
  change. At least six one-way flips are needed to reach that.
- An example with no other check still counts as a regression if its response
  becomes empty.
- **Generation errors** are left out of the pass/fail counts. If significantly more
  examples error than in the baseline, the verdict says so instead.
- **Exact match and valid structure** use the same test per metric.
- **Other metrics** show a 95% interval for the mean difference (normal
  approximation) when there are at least 20 pairs. They are reported as higher
  or lower, never as better or worse.
- "No clear change" is not evidence that two runs are equivalent. Small datasets
  miss small regressions. Several metrics are tested at once without correction,
  so an isolated borderline result may be chance.

The summary warns when something other than the tested change differs: settings,
sampling, reported model, scorer version, hardware or prompt format. **The prompt format matters
when comparing engines:** vLLM, llama.cpp and Transformers use the model's chat template, while
SGLang receives the raw prompt. Semantic or judge scores measured
with different models are not compared.

## LLM judge (optional)

Any registered inference engine can be the judge. It sees the prompt, reference
and response, and returns a score from 1 to 5 with a reason. Unusable replies are
recorded as errors, not guessed. An empty response gets 1 without asking the judge. The prompt is in `workers/app/evaluation/judge.py`.

**The judge has not been validated.** Models favor long answers and their own
style, and a response can try to influence its grade. Before relying on judge
scores, have people rate a sample of your data and measure how well they agree.
Until then a higher judge score isn't evidence of higher quality, and the app
never presents it as such.

## Reproducibility

Defaults are temperature 0 and seed 42. Each run stores its settings, dataset,
the model name the engine reported, embedding model and version, judge model and
prompt version, scorer version and worker hardware.

Limits to know about:

- Repeated samples use seed, seed + 1, and so on. The SGLang adapter doesn't send
  a seed, and the run says so.
- Temperature 0 isn't fully deterministic on GPUs or on servers that batch
  requests. Use 2 or more samples to measure it.
- For vLLM and SGLang, quantization is a label you provide. The app refuses it
  only if the name of the served model says otherwise. For llama.cpp the method selects the file.
- The engine decides which model is served. Check "Model reported by engine".
- Weights are identified by name, not by revision.
