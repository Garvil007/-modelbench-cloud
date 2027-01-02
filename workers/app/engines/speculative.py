"""Speculative decoding of a server. It is fixed when the server starts, so the
worker can only find out what runs there. A benchmark of a server that runs
something else than the user described is refused, never relabelled."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from app.engines.types import EngineNotAvailableError

# The key in benchmark_configurations.extra_params. Must match the backend
# (backend/app/services/speculative_validation.py).
CONFIGURATION_KEY = "speculative_decoding"


@dataclass(frozen=True)
class SpeculativeConfig:
    """What the server is supposed to run."""

    method: str
    target_model: str
    draft_model: str
    # Tokens proposed by the draft per verification step, for every engine.
    num_speculative_tokens: int
    target_revision: str | None = None
    draft_revision: str | None = None
    engine_options: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeculativeState:
    """What a server reports. None always means that it does not say."""

    is_active: bool | None
    # Where the answer comes from, e.g. "/server_info".
    source: str | None = None
    engine_version: str | None = None
    # In the words of the API, or the engine's own if the API has none for it.
    method: str | None = None
    # Every name of the model: a server can offer it under an alias.
    target_names: tuple[str, ...] = ()
    target_revision: str | None = None
    draft_model: str | None = None
    draft_revision: str | None = None
    num_speculative_tokens: int | None = None
    engine_options: Mapping[str, int] = field(default_factory=dict)
    # Names of further settings in use that change the speed or the answers.
    other_settings: tuple[str, ...] = ()
    # The engine makes up which tokens are accepted, to test itself.
    is_synthetic: bool | None = None
    has_acceptance_metrics: bool = False
    detail: str | None = None


def parse_speculative_config(extra_params: object) -> SpeculativeConfig | None:
    """Reads the saved configuration of a run. None for a standard run."""
    raw = extra_params.get(CONFIGURATION_KEY) if isinstance(extra_params, dict) else None
    if raw is None:
        return None
    try:
        if raw["enabled"] is not True:
            return None
        config = SpeculativeConfig(
            method=raw["method"],
            target_model=raw["target_model"],
            draft_model=raw["draft_model"],
            num_speculative_tokens=raw["num_speculative_tokens"],
            target_revision=raw.get("target_revision"),
            draft_revision=raw.get("draft_revision"),
            engine_options=dict(raw.get("engine_options") or {}),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise EngineNotAvailableError("The saved speculative configuration is unreadable") from exc
    texts = (config.method, config.target_model, config.draft_model)
    if not all(isinstance(text, str) and text for text in texts) or (
        type(config.num_speculative_tokens) is not int or config.num_speculative_tokens < 1
    ):
        raise EngineNotAvailableError("The saved speculative configuration is incomplete")
    return config


def _comparisons(
    wanted: SpeculativeConfig, found: SpeculativeState
) -> dict[str, tuple[object, object]]:
    target = wanted.target_model
    if target not in found.target_names:
        target = ", ".join(found.target_names)
    pairs: dict[str, tuple[object, object]] = {
        "method": (wanted.method, found.method),
        "target_model": (wanted.target_model, target or None),
        "target_revision": (wanted.target_revision, found.target_revision),
        "draft_model": (wanted.draft_model, found.draft_model),
        "draft_revision": (wanted.draft_revision, found.draft_revision),
        "num_speculative_tokens": (wanted.num_speculative_tokens, found.num_speculative_tokens),
    }
    options = {
        name: (value, found.engine_options.get(name))
        for name, value in wanted.engine_options.items()
    }
    return {name: pair for name, pair in {**pairs, **options}.items() if pair[0] is not None}


def _undeclared(wanted: SpeculativeConfig, found: SpeculativeState) -> list[str]:
    """Settings that the server reports, that change its speed or output, and
    that the user did not mention."""
    defaults = {"eagle_topk": 1, "num_steps": wanted.num_speculative_tokens}
    options = [
        name
        for name, value in found.engine_options.items()
        if name not in wanted.engine_options and value != defaults.get(name)
    ]
    revisions = [
        name
        for name in ("target_revision", "draft_revision")
        if getattr(found, name) is not None and getattr(wanted, name) is None
    ]
    return [*options, *revisions, *found.other_settings]


def verify(wanted: SpeculativeConfig, found: SpeculativeState, label: str) -> dict:
    """Refuses a server that contradicts the configuration or does not even
    confirm that speculative decoding is on. Returns what to save with the
    result, including which settings nobody could confirm."""
    if found.is_active is None:
        reason = found.detail or "it does not say whether speculative decoding is on"
        raise EngineNotAvailableError(f"The {label} server cannot be verified: {reason}")
    if not found.is_active:
        raise EngineNotAvailableError(
            f"The {label} server runs without speculative decoding. Start it with "
            f"{wanted.method}, or run a standard benchmark"
        )
    if found.is_synthetic:
        raise EngineNotAvailableError(
            f"The {label} server simulates which draft tokens are accepted, so its speed is "
            "not that of real speculative decoding"
        )
    pairs = _comparisons(wanted, found)
    wrong = [
        f"{name} is {actual}, not {expected}"
        for name, (expected, actual) in pairs.items()
        if actual is not None and actual != expected
    ]
    if wrong:
        raise EngineNotAvailableError(
            f"The {label} server runs other speculative decoding: {'; '.join(wrong)}"
        )
    unconfirmed = [name for name, (_, actual) in pairs.items() if actual is None]
    return {
        "method": wanted.method,
        "target_model": wanted.target_model,
        "draft_model": wanted.draft_model,
        "target_revision": found.target_revision or wanted.target_revision,
        "draft_revision": found.draft_revision or wanted.draft_revision,
        "num_speculative_tokens": wanted.num_speculative_tokens,
        "engine_options": dict(found.engine_options or wanted.engine_options),
        "engine_version": found.engine_version,
        "source": found.source,
        "verified": [name for name in pairs if name not in unconfirmed],
        "unconfirmed": unconfirmed,
        "undeclared": _undeclared(wanted, found),
        # Null if the engine does not tell real acceptance from simulated.
        "is_synthetic": found.is_synthetic,
        "has_acceptance_metrics": found.has_acceptance_metrics,
        "detail": found.detail,
    }
