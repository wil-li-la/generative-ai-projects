"""Cross-encoder reranking helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


def _clamp_top_k(top_k: int | None, item_count: int) -> int:
    if item_count <= 0:
        return 0
    if top_k is None:
        return item_count
    if top_k <= 0:
        raise ValueError("top_k must be positive when provided")
    return max(1, min(40, top_k, item_count))


def rerank_by_scores(
    chunks: Sequence[str],
    scores: Sequence[float],
    top_k: int | None = None,
) -> list[str]:
    """Return chunks sorted by descending reranker score."""
    if len(chunks) != len(scores):
        raise ValueError("chunks and scores must have the same length")

    usable: list[tuple[int, str, float]] = []
    for idx, (chunk, score) in enumerate(zip(chunks, scores)):
        if not chunk.strip():
            continue
        score_float = float(score)
        if not np.isfinite(score_float):
            raise ValueError("reranker scores must contain only finite values")
        usable.append((idx, chunk, score_float))

    if not usable:
        return ["No document text available."]

    ranked = sorted(usable, key=lambda item: (-item[2], item[0]))
    return [chunk for _, chunk, _ in ranked[: _clamp_top_k(top_k, len(ranked))]]


class CrossEncoderReranker:
    """Rerank candidate chunks using a local sentence-transformers cross-encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, question: str, chunks: Sequence[str]) -> np.ndarray:
        usable_chunks = [chunk for chunk in chunks if chunk.strip()]
        if not usable_chunks:
            return np.empty((0,), dtype="float32")

        pairs = [(question, chunk) for chunk in usable_chunks]
        scores = self.model.predict(
            pairs,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(scores, dtype="float32")

    def rerank(
        self,
        question: str,
        chunks: Sequence[str],
        top_k: int | None = None,
    ) -> list[str]:
        usable_chunks = [chunk for chunk in chunks if chunk.strip()]
        scores = self.score(question, usable_chunks)
        return rerank_by_scores(usable_chunks, scores, top_k=top_k)
