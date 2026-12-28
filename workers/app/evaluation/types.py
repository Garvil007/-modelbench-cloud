from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalExample:
    id: str
    position: int
    prompt: str
    expected_output: str | None = None
    reference_answer: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def similarity_reference(self) -> str | None:
        """Text that ROUGE-L and semantic similarity compare against."""
        return self.reference_answer or self.expected_output


@dataclass(frozen=True)
class EvalSettings:
    temperature: float = 0.0
    top_p: float = 1.0
    max_output_tokens: int = 256
    seed: int = 42
    consistency_samples: int = 1


@dataclass(frozen=True)
class GeneratedResponse:
    """What the engine returned for one example. `text` is the primary
    sample; `extra_samples` are repeats used only for consistency."""

    example_id: str
    position: int
    text: str | None
    latency_ms: float | None = None
    tokens_generated: int | None = None
    finish_reason: str | None = None
    extra_samples: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class ScoredResponse:
    metrics: dict
    outcome: str  # passed | failed | unscored | error
    failure_reasons: list[str]
