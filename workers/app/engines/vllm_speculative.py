"""Reads what a vLLM server reveals about its speculative decoding. The formats
are those of vLLM 0.10.2 and 0.36.0."""

from __future__ import annotations

import re

from app.engines.speculative import SpeculativeState

METRICS_ONLY = (
    "Only the metrics were readable. They show that speculative decoding is on, but not "
    "the method or the draft model. vLLM reveals those with VLLM_SERVER_DEV_MODE=1, which "
    "also opens endpoints that control the server: use it in a private network only"
)
ACCEPTED_TOKENS = "vllm:spec_decode_num_accepted_tokens_total"
_POSITION = re.compile(
    r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{.*\bposition="(\d+)"', re.MULTILINE
)
_MODEL = re.compile(r"\bmodel='([^']*)'")
_METHOD = re.compile(r"\bmethod='([^']*)'")
_TOKENS = re.compile(r"\bnum_spec_tokens=(\d+)")
_TEXT_CONFIG = re.compile(r"\bspeculative_config=(None\b|SpeculativeConfig\([^)\n]*\))")
SYNTHETIC = "synthetic"
# Accepts tokens that the target model would not have chosen.
LOSSY = "fly"
TOKENS_BY_BATCH_SIZE = "num_speculative_tokens_per_batch_size"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: object) -> int | None:
    return value if type(value) is int else None


def _other_settings(speculative: dict) -> tuple[str, ...]:
    """What makes "3 tokens, same answers as the target model" untrue."""
    in_use = {
        TOKENS_BY_BATCH_SIZE: bool(speculative.get(TOKENS_BY_BATCH_SIZE)),
        "rejection_sample_method": speculative.get("rejection_sample_method") == LOSSY,
    }
    return tuple(name for name, is_used in in_use.items() if is_used)


def _from_text(config: str) -> SpeculativeState | None:
    """vLLM 0.10.2 only prints its configuration as one line of text."""
    found = _TEXT_CONFIG.search(config)
    if found is None:
        return None
    if found[1] == "None":
        return SpeculativeState(is_active=False)
    method, model, tokens = (p.search(found[1]) for p in (_METHOD, _MODEL, _TOKENS))
    target = _MODEL.search(config[: found.start()])
    return SpeculativeState(
        is_active=True,
        method=method[1] if method else None,
        draft_model=model[1] if model else None,
        num_speculative_tokens=int(tokens[1]) if tokens else None,
        target_names=(target[1],) if target else (),
    )


def _from_object(config: dict) -> SpeculativeState | None:
    if "speculative_config" not in config:
        return None
    speculative = config["speculative_config"]
    if speculative is None:
        return SpeculativeState(is_active=False)
    if not isinstance(speculative, dict):
        return None
    target = config.get("model_config")
    target = target if isinstance(target, dict) else {}
    sampling = speculative.get("rejection_sample_method")
    return SpeculativeState(
        is_active=True,
        # A plugin reports the built-in method it is based on as its method.
        method=_text(speculative.get("custom_method")) or _text(speculative.get("method")),
        draft_model=_text(speculative.get("model")),
        draft_revision=_text(speculative.get("revision")),
        num_speculative_tokens=_count(speculative.get("num_speculative_tokens")),
        target_names=(name,) if (name := _text(target.get("model"))) else (),
        target_revision=_text(target.get("revision")),
        other_settings=_other_settings(speculative),
        is_synthetic=sampling == SYNTHETIC if isinstance(sampling, str) else None,
    )


def read_server_info(body: dict) -> SpeculativeState | None:
    """None if the answer has an unknown shape."""
    config = body.get("vllm_config")
    if isinstance(config, str):
        return _from_text(config)
    return _from_object(config) if isinstance(config, dict) else None


def read_metrics(text: str) -> SpeculativeState:
    """vLLM creates these counters at startup, one per draft position, and only
    if speculative decoding is on. So they count the tokens before any request."""
    if "vllm:" not in text:
        return SpeculativeState(is_active=None, detail="its metrics are not those of vLLM")
    if ACCEPTED_TOKENS not in text:
        return SpeculativeState(is_active=False)
    positions = {int(position) for position in _POSITION.findall(text)}
    return SpeculativeState(
        is_active=True,
        num_speculative_tokens=len(positions) or None,
        has_acceptance_metrics=True,
        detail=METRICS_ONLY,
    )
