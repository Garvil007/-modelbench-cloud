# Speculative decoding: implementation plan

Day 1 is the foundation: describe, validate, verify, record. Measuring what is special about
speculative decoding comes after it.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Who switches it on? | The person who starts the server | It cannot be changed in a running vLLM or SGLang server, and the worker never starts servers |
| How do we know it is on? | The worker asks before measuring, and refuses if it cannot tell | A standard run labelled as speculative would be worse than no result |
| New adapters? | No. `BaseInferenceEngine.detect_speculative` with an honest default | The requests are the same; only the detection differs |
| Where are the rules? | Declared per release in one module of the backend | One place to read and extend, the form asks the API |
| New tables or columns? | No | `benchmark_configurations.extra_params`, `inference_engines.version` and `benchmark_results.hardware_metadata` exist |
| vLLM without dev mode? | Allowed, with method and draft model marked as unconfirmed | Dev mode is unsafe on a shared network, so it must not be required |

## Configuration schema

`SpeculativeDecodingConfig` in `backend/app/schemas/speculative.py`; the fields are in the
[guide](speculative-decoding.md#settings). Unknown fields are refused. Checks in two steps:

1. Schema: types, 1 to 64 tokens, known method.
2. `services/speculative_validation.py`: complete, same target as the engine, draft differs
   from target, method possible for this engine, version and architecture, known options,
   GPU memory. All problems are reported at once.

## Backend API

| Endpoint | Purpose |
|---|---|
| `GET /speculative-decoding/capabilities` | What an engine type can do. `?engine_version=` and `?architecture=` make it exact |
| `POST /speculative-decoding/validate` | All problems, notes and the command for the server. Starts nothing |
| `POST /speculative-decoding/engines/{id}/detect` | Asks the running server, through the worker |
| `POST /benchmarks` | New optional field `speculative_decoding` |
| `GET /benchmarks…` | The same field, null for a standard run |

Nothing existing was renamed or removed. A `configuration_id` that belongs to a speculative
run is refused, because it would skip the checks.

## Database

No migration. The settings are a `benchmark_configurations` row that belongs to the run,
under `extra_params.speculative_decoding`.

## Worker

- `benchmark/runner.py` verifies after connecting and before the warm-up, only if the run
  asks for it.
- `engines/speculative.py` compares; it knows nothing about engines.
- Task `inference.detect_speculative` answers the form.
- Settings that cannot be read fail the run instead of falling back to a standard one.

## Inference adapters

| Adapter | Change |
|---|---|
| vLLM | `/server_info`, then `/metrics`; `/version` |
| SGLang | `/server_info`, then `/get_server_info` |
| llama.cpp, Transformers | "Cannot be verified" |

`generate` and `generate_stream` are unchanged in all of them.

## Frontend

- `components/benchmark/speculative-section.tsx`: the form section, off by default. It asks
  the API only when switched on.
- `hooks/use-speculative.ts`: capabilities, validation and detection.
- `components/benchmark/speculative-summary.tsx`: confirmed and unconfirmed settings of a
  result.
- Repeating a run keeps its settings. Charts never join standard and speculative runs.

## Tests

| Case | Where |
|---|---|
| Valid, invalid, missing draft model, unsupported engine and architecture, token count | `backend/tests/test_speculative.py` |
| Standard run stored as before | the same file |
| Servers that match, differ, hide it, simulate it or do not run it | `workers/tests/test_speculative.py` |
| Standard, GGUF and AWQ runs | The existing suites, unchanged |
| Form, repeat, result | `frontend/src/components/benchmark/benchmark-wizard.test.tsx` |

## Day 2

1. Measure a benchmark with a real draft model on a GPU: run all of
   `workers/integration/test_speculative_server.py` against vLLM, and add SGLang to it. This
   comes first: only vLLM 0.36.0's answers are known to be read correctly.
2. Collect the acceptance rate: SGLang per request, vLLM as a difference of its counters,
   null when other traffic was possible.
3. Compare a standard with a speculative run of the same workload, with output equality.
4. Notice speculative decoding on a run that was described as standard.
5. Load tests and quantization comparisons with speculative decoding.
6. Detection for llama.cpp, then assisted generation in Transformers.
