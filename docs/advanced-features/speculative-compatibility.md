# Speculative decoding: compatibility

Read from the source code of four releases on 31 December 2026: vLLM 0.10.2 and 0.36.0,
SGLang 0.5.5 and 1.0.1. These are the releases this project was
[tested with](../testing.md#last-results), and current ones. **No combination was run with a
real draft model**, so "supported" means that the release has code for it, not that it was
seen working.

The rules are in `backend/app/services/speculative_support.py`, the lists of architectures in
`speculative_architectures.py`.

## Methods

| Method | vLLM 0.10.2 | vLLM 0.36.0 | SGLang 0.5.5 | SGLang 1.0.1 |
|---|---|---|---|---|
| EAGLE-3 | 6 architectures | 131 architectures | 16 architectures | 59 architectures |
| EAGLE | Llama, Llama 4, MiniCPM | also Mistral, Mistral Large 3, Cohere | 30 architectures | 111 architectures |
| Medusa | Yes | **No**, removed | **No** | **No** |
| Draft model | **No**, `NotImplementedError` | Yes, same vocabulary needed | Yes, `STANDALONE` | Yes, `STANDALONE` |

| Engine in ModelBench | Status |
|---|---|
| Transformers | **Not supported.** The library has assisted generation (`assistant_model`), but the adapter does not use it |
| llama.cpp | **Not supported.** `llama-server` has `--spec-type` and draft models, but the adapter cannot check them yet |

## How a status is chosen

| Status | Meaning | Can it be started? |
|---|---|---|
| Supported | Every release that could apply has code for it | Yes |
| Not certain | The releases disagree, the version lies outside the checked range, or the architecture is unknown | Yes, with the reason shown |
| Not supported | No release that could apply can do it | No |

- The version comes from the server, through **Check the running server**. Without it, all
  checked releases have to agree.
- Between two checked releases, both neighbours have to agree.
- An older or newer release is never more than "not certain".

## Architectures

- **vLLM, EAGLE-3**: 0.10.2 accepts only targets whose model type contains `llama` or `qwen`
  and whose class implements `SupportsEagle3`. 0.36.0 needs only the class.
- **vLLM, EAGLE**: depends on the draft class, `EagleLlamaForCausalLM` and so on. A target
  without one of that name is "not certain", because the draft model decides.
- **SGLang, EAGLE-3**: the class needs `set_eagle3_layers_to_capture`; EAGLE needs
  `get_embed_and_head`. Inherited methods count.
- **Draft model**: no list. The draft has to share the vocabulary of the target, which
  ModelBench cannot check.

A draft model only fits the target it was trained for. ModelBench cannot check that either.
With a wrong one the server refuses to start, or hardly any token is accepted.

## Configuration

| | vLLM | SGLang |
|---|---|---|
| Method | `--speculative-config` JSON: `method` | `--speculative-algorithm` `EAGLE`, `EAGLE3`, `STANDALONE` |
| Draft model | `model`, `revision` | `--speculative-draft-model-path`, `--speculative-draft-model-revision` |
| Tokens | `num_speculative_tokens` | `--speculative-num-steps`, `--speculative-eagle-topk`, `--speculative-num-draft-tokens` |
| Shape | One line of tokens | A tree if `eagle-topk` is above 1 |

With `eagle-topk` 1, SGLang needs `num-draft-tokens` = `num-steps` + 1. `STANDALONE` does not
work with data-parallel attention.

## What a server reveals

| Engine | Source | Contains |
|---|---|---|
| vLLM 0.36.0 | `GET /server_info?config_format=json`, only with `VLLM_SERVER_DEV_MODE=1` | Everything |
| vLLM 0.10.2 | `GET /server_info`, only with `VLLM_SERVER_DEV_MODE=1` | The same as text |
| vLLM | `GET /metrics` | `vllm:spec_decode_*` exist only if it is on, with one counter per token position |
| vLLM | `GET /version` | Version |
| SGLang 1.0.1 | `GET /server_info` | All arguments and the version |
| SGLang 0.5.5 | `GET /get_server_info` | The same |

On 1 January 2027, a real vLLM 0.36.0 server with a real draft model answered all three vLLM
addresses, and the readers understood them. vLLM 0.10.2 and SGLang were only compared with the
source code, except that the reader of `/metrics` was also checked with the output of 0.10.2's
own metrics class.

## Acceptance metrics

Available in the engines, **not collected by ModelBench yet**.

| Engine | Metric | Scope |
|---|---|---|
| vLLM | `vllm:spec_decode_num_drafts`, `_num_draft_tokens`, `_num_accepted_tokens`, `_num_accepted_tokens_per_pos` | Whole server. Needs a difference before and after, and no other traffic |
| vLLM 0.36.0 | `--per-request-spec-decode-metrics` | Per request, experimental |
| SGLang | `meta_info.spec_accept_rate`, `spec_accept_length`, `spec_verify_ct` | Per request |

Acceptance rate = accepted tokens / proposed tokens.

## Evidence

| Statement | File in the release |
|---|---|
| vLLM 0.10.2 methods, refused draft model, `llama` and `qwen` | `vllm/config/__init__.py`, `SpeculativeConfig` |
| vLLM 0.36.0 methods, vocabulary, `synthetic` | `vllm/config/speculative.py` |
| vLLM architectures and draft classes | `vllm/model_executor/models/registry.py` and the model classes |
| vLLM counters | `vllm/v1/spec_decode/metrics.py` |
| SGLang algorithms and arguments | `python/sglang/srt/server_args.py` |
| SGLang architectures | `python/sglang/srt/models/` |
| SGLang simulated acceptance | `python/sglang/srt/environ.py` |

Official guides: [vLLM](https://docs.vllm.ai/en/latest/features/speculative_decoding/),
[SGLang](https://docs.sglang.io/advanced_features/speculative_decoding.html). They describe
the newest version, which is why the rules follow the source code of a fixed one.

## Adding a release

1. Read the files above in the new release's tag.
2. List the architectures. Do not search for names: models inherit the support. Parse the
   classes with Python's `ast`, start with those that name `SupportsEagle3` (vLLM) or define
   the methods listed under *Architectures* (SGLang), and add subclasses until nothing
   changes. For vLLM, map the classes back to architecture names with the registry.
3. Add the lists to `speculative_architectures.py` and an `EngineRelease`, in order of
   version, to `speculative_support.py`. A test checks that it covers every method.
4. Compare the answers of `/server_info` and `/metrics` with the parsers in
   `workers/app/engines`, and add them to `workers/tests/test_speculative.py`.
