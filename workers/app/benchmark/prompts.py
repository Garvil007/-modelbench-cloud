from __future__ import annotations

_BASE_CORPUS: dict[str, str] = {
    "general": (
        "Describe the main idea in a few sentences, covering context, key "
        "details, and a clear conclusion that ties the discussion together. "
    ),
    "coding": (
        "Write a short function that solves the stated problem, then explain "
        "the approach, the time complexity, and any edge cases it handles. "
    ),
    "summarization": (
        "Summarize the following passage into a concise overview that keeps "
        "the most important facts while dropping redundant detail. "
    ),
}

DEFAULT_DATASET = "general"

PROMPT_DATASETS: tuple[str, ...] = tuple(_BASE_CORPUS)

_WORDS_PER_TOKEN = 0.75  # rough English heuristic; no tokenizer is loaded here.


def approx_token_count(text: str) -> int:
    """Approximate token count for generated text (word-based heuristic;
    the engines' streaming API returns text chunks, not token counts)."""
    words = len(text.split())
    return round(words / _WORDS_PER_TOKEN) if words else 0


def build_prompt(dataset: str, input_tokens: int) -> str:
    """Builds a prompt of approximately `input_tokens` tokens from a named
    built-in dataset, by repeating that dataset's base passage.

    This sizing is an approximation (word count, not an actual tokenizer),
    used only to shape a repeatable, configurable workload — it is never
    reported as a measured metric itself.
    """
    base = _BASE_CORPUS.get(dataset, _BASE_CORPUS[DEFAULT_DATASET])
    target_words = max(1, round(input_tokens * _WORDS_PER_TOKEN))
    words = (base * ((target_words // len(base.split())) + 1)).split()
    return " ".join(words[:target_words])
