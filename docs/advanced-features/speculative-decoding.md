# Speculative decoding

A small draft model proposes several tokens, and the large target model checks them in one
step. Accepted tokens are generated faster; rejected ones are wasted work. Whether it helps
depends on the models, the prompts and the load, which is why it is worth measuring.

ModelBench can run a benchmark against a server that uses speculative decoding, after
checking that the server really does. It does not measure the acceptance rate yet; see the
[implementation plan](implementation-plan.md).

**No benchmark has been measured with a real draft model yet.** The check before it has: a
real vLLM 0.36.0 server was recognized, and wrong descriptions of it were refused. See the
[test results](../testing.md#last-results). vLLM 0.10.2, SGLang and the compatibility rules
were only compared with the engines' source code.

## How it works

Speculative decoding is fixed when a vLLM or SGLang server starts, and ModelBench never
starts servers. So you describe what your server runs, and the worker compares:

```mermaid
flowchart LR
  Form[Benchmark form] -->|description| API
  API -->|known to be impossible: 422| Form
  API -->|queued run| Worker
  Worker -->|what do you run?| Server[vLLM or SGLang]
  Server --> Check{matches?}
  Check -->|no, or it does not say| Failed[Run fails, nothing measured]
  Check -->|yes| Measure[Same benchmark as always]
```

1. **The API** refuses what the checked engine releases cannot do, and incomplete settings.
2. **The worker** asks the server before the first request. It fails the run if speculative
   decoding is off, if a setting differs, if the server simulates acceptance, or if it does
   not say.
3. **The result** keeps which settings the server confirmed and which are only your
   statement (`hardware_metadata.speculative_decoding`).

Without the section, a run is stored and measured exactly as before.

## Using it

1. Start the server. The form shows the command for your settings, for example:

   ```bash
   VLLM_SERVER_DEV_MODE=1 vllm serve meta-llama/Llama-3.1-8B-Instruct --speculative-config \
     '{"method":"eagle3","model":"yuhuili/EAGLE3-LLaMA3.1-Instruct-8B","num_speculative_tokens":3}'

   python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct \
     --speculative-algorithm EAGLE3 \
     --speculative-draft-model-path yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
     --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
   ```

   > **Security:** `VLLM_SERVER_DEV_MODE=1` also opens vLLM's development endpoints, which
   > can control the server, and the API key does not protect them. Use it only on a network
   > that nobody else can reach. Without it a run still works, but the server confirms less.

2. Add the server under **Settings → Add engine**.
3. In **Benchmarks**, open *Speculative Decoding*, switch it on and fill it in. **Check the
   running server** shows what it reports and saves its version, which makes the
   compatibility check more exact.
4. Start the benchmark. For a comparison, run the same workload against a second server
   without speculative decoding. The Performance page warns when two runs differ in this.

## What the server confirms

| Setting | SGLang | vLLM with dev mode | vLLM without |
|---|---|---|---|
| Speculative decoding is on | Yes | Yes | Yes, from its metrics |
| Speculative tokens | Yes | Yes | Yes, from its metrics |
| Method, draft model | Yes | Yes | **No**, listed as unconfirmed |
| Target model | Yes | Yes | Yes, from its model list |
| Revisions | If the server was given one | If the server was given one | No |
| Simulated acceptance | Cannot be seen | Yes, and refused | Cannot be seen |

SGLang simulates acceptance if its process has `SGLANG_SIMULATE_ACC_LEN` set, vLLM with
`"rejection_sample_method": "synthetic"`. Both exist for testing and make results worthless.

## Settings

Sent as `speculative_decoding` with `POST /api/v1/benchmarks`:

| Field | Meaning |
|---|---|
| `enabled` | `false` or a missing object is a standard run |
| `method` | `eagle3`, `eagle`, `medusa` or `draft_model` |
| `target_model`, `target_revision` | Empty: the model that the engine runs |
| `draft_model`, `draft_revision` | Name or path, as given to the server. Required |
| `num_speculative_tokens` | 1 to 64 tokens that the draft proposes per step |
| `engine_options` | SGLang only: `num_steps`, `eagle_topk` |
| `hardware_requirements.min_gpu_memory_gb` | Compared with the chosen GPU, if there is one |

The same number means the same in both engines. SGLang's own
`--speculative-num-draft-tokens` also counts the token of the target model, so it is one
higher; ModelBench converts it.

For a tree, SGLang can propose at most `eagle_topk + (num_steps - 1) × eagle_topk²` tokens.

If the server reports a tree, other steps, a revision, a token count that changes with the load
(vLLM's `num_speculative_tokens_per_batch_size`) or lossy acceptance (vLLM's
`"rejection_sample_method": "fly"`) that you did not enter, the run is not refused: the result
names it, and charts keep it apart from other setups. vLLM reveals the last two only in
development mode.

Saved runs also have `compatibility` and `compatibility_notes`, as judged when they started.

## Messages

| Message | What to do |
|---|---|
| … needs a draft model | Name the draft model that the server was started with |
| … has no EAGLE-3 support for … | This release cannot run that architecture. See [compatibility](speculative-compatibility.md) |
| ModelBench's … adapter … | Use a vLLM or SGLang server |
| … runs without speculative decoding | Restart the server with the command shown |
| … cannot be verified | The server hides its configuration and its metrics. Check `/metrics` or dev mode |
| method is …, not … | Correct the form, or restart the server |
| Result: *Not confirmed by the worker* | The worker is older than the API. Update it and run again |

## Deployment

Update the workers before the API. An old worker does not know the setting and would run a
standard benchmark; the result page then says that nothing was confirmed.
