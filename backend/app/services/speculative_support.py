"""Which engine release can run which speculative decoding method.

Every entry was read from the source code of the release it names. Other
releases are never assumed to behave the same: between two checked releases a
method only counts as supported if both agree. The evidence is listed in
docs/advanced-features/speculative-compatibility.md."""

import re
from dataclasses import dataclass, field

from app.models.enums import CompatibilityStatus, EngineType, SpeculativeMethod
from app.services import speculative_architectures as architectures

Version = tuple[int, int, int]

METHOD_LABELS = {
    SpeculativeMethod.EAGLE3: "EAGLE-3",
    SpeculativeMethod.EAGLE: "EAGLE",
    SpeculativeMethod.MEDUSA: "Medusa",
    SpeculativeMethod.DRAFT_MODEL: "Draft model",
}


@dataclass(frozen=True)
class MethodSupport:
    # Set if the release cannot run the method at all.
    refusal: str | None = None
    # Targets the release has code for. None if it does not depend on the target.
    architectures: frozenset[str] | None = None
    # Whether the release refuses every other target when it starts.
    refuses_other_architectures: bool = True


@dataclass(frozen=True)
class EngineRelease:
    version: Version
    methods: dict[SpeculativeMethod, MethodSupport]

    @property
    def label(self) -> str:
        return ".".join(map(str, self.version))


@dataclass(frozen=True)
class EngineOption:
    name: str
    label: str
    hint: str
    min: int
    max: int


@dataclass(frozen=True)
class EngineSupport:
    label: str
    notes: str
    releases: tuple[EngineRelease, ...] = ()
    options: tuple[EngineOption, ...] = ()
    hardware: str = ""
    acceptance_metrics: str | None = None


@dataclass(frozen=True)
class Assessment:
    status: CompatibilityStatus
    reasons: list[str] = field(default_factory=list)


_BOTH_MODELS_IN_MEMORY = (
    "The server needs memory for the target and the draft model together. ModelBench "
    "does not load either of them, so it cannot check this."
)

ENGINE_SUPPORT: dict[EngineType, EngineSupport] = {
    EngineType.VLLM: EngineSupport(
        label="vLLM",
        notes=(
            "Set with --speculative-config when the server starts. Without "
            "VLLM_SERVER_DEV_MODE=1 the server only reveals that speculative decoding is "
            "on and with how many tokens, not the method or the draft model."
        ),
        releases=(
            EngineRelease(
                (0, 10, 2),
                {
                    SpeculativeMethod.EAGLE3: MethodSupport(
                        architectures=architectures.VLLM_0_10_2_EAGLE3
                    ),
                    SpeculativeMethod.EAGLE: MethodSupport(
                        architectures=frozenset(
                            {"LlamaForCausalLM", "Llama4ForCausalLM", "MiniCPMForCausalLM"}
                        ),
                        refuses_other_architectures=False,
                    ),
                    SpeculativeMethod.MEDUSA: MethodSupport(),
                    SpeculativeMethod.DRAFT_MODEL: MethodSupport(
                        refusal="it stops with NotImplementedError for a draft model"
                    ),
                },
            ),
            EngineRelease(
                (0, 36, 0),
                {
                    SpeculativeMethod.EAGLE3: MethodSupport(
                        architectures=architectures.VLLM_0_36_0_EAGLE3
                    ),
                    SpeculativeMethod.EAGLE: MethodSupport(
                        architectures=frozenset(
                            {
                                "CohereForCausalLM",
                                "LlamaForCausalLM",
                                "Llama4ForCausalLM",
                                "MiniCPMForCausalLM",
                                "MistralForCausalLM",
                                "MistralLarge3ForCausalLM",
                            }
                        ),
                        refuses_other_architectures=False,
                    ),
                    SpeculativeMethod.MEDUSA: MethodSupport(refusal="Medusa was removed"),
                    SpeculativeMethod.DRAFT_MODEL: MethodSupport(),
                },
            ),
        ),
        hardware=_BOTH_MODELS_IN_MEMORY,
        acceptance_metrics="Counters for the whole server at /metrics (vllm:spec_decode_*)",
    ),
    EngineType.SGLANG: EngineSupport(
        label="SGLang",
        notes=(
            "Set with --speculative-algorithm when the server starts. The server reports "
            "its complete configuration, so the worker checks all of it."
        ),
        releases=(
            EngineRelease(
                (0, 5, 5),
                {
                    SpeculativeMethod.EAGLE3: MethodSupport(
                        architectures=architectures.SGLANG_0_5_5_EAGLE3
                    ),
                    SpeculativeMethod.EAGLE: MethodSupport(
                        architectures=architectures.SGLANG_0_5_5_EAGLE
                    ),
                    SpeculativeMethod.MEDUSA: MethodSupport(refusal="it has no Medusa algorithm"),
                    SpeculativeMethod.DRAFT_MODEL: MethodSupport(),
                },
            ),
            EngineRelease(
                (1, 0, 1),
                {
                    SpeculativeMethod.EAGLE3: MethodSupport(
                        architectures=architectures.SGLANG_1_0_1_EAGLE3
                    ),
                    SpeculativeMethod.EAGLE: MethodSupport(
                        architectures=architectures.SGLANG_1_0_1_EAGLE
                    ),
                    SpeculativeMethod.MEDUSA: MethodSupport(refusal="it has no Medusa algorithm"),
                    SpeculativeMethod.DRAFT_MODEL: MethodSupport(),
                },
            ),
        ),
        options=(
            EngineOption(
                "num_steps",
                "Draft steps",
                "--speculative-num-steps. With one branch it equals the speculative tokens.",
                1,
                64,
            ),
            EngineOption(
                "eagle_topk",
                "Branches per step",
                "--speculative-eagle-topk. More than 1 drafts a tree instead of a line.",
                1,
                64,
            ),
        ),
        hardware=_BOTH_MODELS_IN_MEMORY,
        acceptance_metrics="Per request in the answer (meta_info.spec_*)",
    ),
    EngineType.TRANSFORMERS: EngineSupport(
        label="Transformers",
        notes=(
            "ModelBench's Transformers adapter does not load a draft model. The library "
            "has assisted generation, but nothing here uses it yet."
        ),
    ),
    EngineType.LLAMACPP: EngineSupport(
        label="llama.cpp",
        notes=(
            "ModelBench's llama.cpp adapter cannot check the speculative decoding of a "
            "server yet, although llama-server itself can run draft models."
        ),
    ),
}


def parse_version(text: str | None) -> Version | None:
    """Ignores what follows the numbers, as in 0.36.0+cpu."""
    match = re.match(r"v?(\d{1,6})\.(\d{1,6})(?:\.(\d{1,6}))?", text or "")
    if match is None:
        return None
    major, minor, patch = match.groups(default="0")
    return int(major), int(minor), int(patch)


def _assess_release(
    engine: EngineSupport,
    release: EngineRelease,
    method: SpeculativeMethod,
    architecture: str | None,
) -> Assessment:
    support, name = release.methods[method], f"{engine.label} {release.label}"
    label = METHOD_LABELS[method]
    if support.refusal:
        return Assessment(
            CompatibilityStatus.UNSUPPORTED, [f"{name} cannot run {label}: {support.refusal}"]
        )
    if support.architectures is None or architecture in support.architectures:
        return Assessment(CompatibilityStatus.SUPPORTED)
    if architecture is None:
        return Assessment(
            CompatibilityStatus.UNVERIFIED,
            [f"{label} depends on the model's architecture, which is not recorded for this model"],
        )
    if support.refuses_other_architectures:
        return Assessment(
            CompatibilityStatus.UNSUPPORTED, [f"{name} has no {label} support for {architecture}"]
        )
    return Assessment(
        CompatibilityStatus.UNVERIFIED,
        [f"{name} has no {label} draft class named after {architecture}"],
    )


def _closest_releases(
    releases: tuple[EngineRelease, ...], version: Version | None
) -> tuple[list[EngineRelease], bool]:
    """The checked releases around a version, and whether it lies within them."""
    if version is None:
        return list(releases), True
    below = [release for release in releases if release.version <= version]
    above = [release for release in releases if release.version >= version]
    if not below or not above:
        return [releases[0] if not below else releases[-1]], False
    # One release if it is this very version, otherwise its two neighbours.
    return [r for r in releases if below[-1].version <= r.version <= above[0].version], True


def assess(
    engine_type: EngineType,
    method: SpeculativeMethod,
    architecture: str | None = None,
    engine_version: str | None = None,
) -> Assessment:
    engine = ENGINE_SUPPORT[engine_type]
    if not engine.releases:
        return Assessment(CompatibilityStatus.UNSUPPORTED, [engine.notes])
    releases, is_in_range = _closest_releases(engine.releases, parse_version(engine_version))
    results = [_assess_release(engine, release, method, architecture) for release in releases]
    reasons = list(dict.fromkeys(reason for result in results for reason in result.reasons))
    statuses = {result.status for result in results}
    if not is_in_range:
        checked = ", ".join(release.label for release in engine.releases)
        reasons.append(
            f"{engine.label} {engine_version} was not checked. The checked releases are {checked}"
        )
    elif len(statuses) == 1:
        return Assessment(statuses.pop(), reasons)
    elif CompatibilityStatus.UNSUPPORTED in statuses:
        reasons.append(f"It depends on the version of the {engine.label} server")
    return Assessment(CompatibilityStatus.UNVERIFIED, reasons)
