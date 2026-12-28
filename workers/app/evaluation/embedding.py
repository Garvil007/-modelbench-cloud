from __future__ import annotations

from importlib.metadata import version
from typing import Protocol

import numpy as np


class EmbedderUnavailableError(Exception):
    """The embedding backend is missing or its model could not be loaded."""


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[np.ndarray]: ...

    def describe(self) -> dict: ...


class FastEmbedEmbedder:
    """Local CPU embeddings through ONNX Runtime, independent of the torch
    install the Transformers engine needs. Downloads the model on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=model_name)
        except Exception as exc:
            raise EmbedderUnavailableError(
                f"Embedding model '{model_name}' could not be loaded: {exc}"[:500]
            ) from exc

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return list(self._model.embed(texts))

    def describe(self) -> dict:
        return {"model": self._model_name, "backend": f"fastembed {version('fastembed')}"}


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right)) / denominator if denominator else 0.0


def semantic_similarities(embedder: Embedder, pairs: list[tuple[str, str]]) -> list[float]:
    """Cosine similarity for each (response, reference) pair. A blank response
    scores 0.0 by convention, so silence cannot drop out of the average."""
    scored = [index for index, (response, _) in enumerate(pairs) if response.strip()]
    if not scored:
        return [0.0] * len(pairs)
    vectors = embedder.embed(
        [pairs[index][0] for index in scored] + [pairs[index][1] for index in scored]
    )
    responses, references = vectors[: len(scored)], vectors[len(scored) :]
    by_index = {
        index: cosine_similarity(response, reference)
        for index, response, reference in zip(scored, responses, references, strict=True)
    }
    return [by_index.get(index, 0.0) for index in range(len(pairs))]
