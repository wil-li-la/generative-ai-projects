"""Per-paper hybrid retrieval.

Pipeline: multi-query dense + BM25 ranklists → Reciprocal Rank Fusion →
top candidate_k → cross-encoder rerank → linear blend of normalized RRF
and rerank scores → final ranked list.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from bm25 import BM25Retriever


class Embedder(Protocol):
    def encode_texts(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, query: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, question: str, chunks: list[str]) -> np.ndarray: ...


def dedupe_chunks(chunks: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for chunk in chunks:
        key = " ".join(chunk.split()).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(chunk)
    return out


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype="float32")
    if values.size == 0:
        return values
    if not np.isfinite(values).all():
        raise ValueError("scores must contain only finite values")
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def _rrf_fuse(ranklists: list[list[int]], num_items: int, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion over rank position (1-indexed)."""
    fused = np.zeros(num_items, dtype="float64")
    for ranklist in ranklists:
        for rank, idx in enumerate(ranklist):
            if 0 <= idx < num_items:
                fused[idx] += 1.0 / (k + rank + 1)
    return fused


def _dense_rank(embedder: Embedder, chunk_vectors: np.ndarray, query: str) -> list[int]:
    query_vector = np.ascontiguousarray(
        np.asarray(embedder.encode_query(query), dtype="float32")
    )
    if query_vector.ndim != 1 or query_vector.shape[0] != chunk_vectors.shape[1]:
        raise ValueError("query embedding shape does not match chunk embeddings")
    scores = chunk_vectors @ query_vector
    return np.argsort(-scores).tolist()


def retrieve_ranked(
    question: str,
    chunks: list[str],
    embedder: Embedder,
    reranker: Reranker | None,
    *,
    candidate_k: int = 30,
    rerank_alpha: float = 0.5,
    query_variants: list[str] | None = None,
    use_bm25: bool = True,
    return_scores: bool = False,
) -> list[str] | tuple[list[str], list[float]]:
    """Return chunks ranked best-first across the hybrid pipeline.

    When return_scores=True, returns (chunks, blended-scores) so callers can
    apply dynamic-K policies (e.g., threshold, knee detection).
    """
    if not 0.0 <= rerank_alpha <= 1.0:
        raise ValueError("rerank_alpha must be in [0, 1]")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive")

    usable = [chunk for chunk in chunks if chunk and chunk.strip()]
    if not usable:
        return ["No document text available."]

    deduped = dedupe_chunks(usable)
    variants = [q for q in (query_variants or [question]) if q and q.strip()]
    if not variants:
        variants = [question]

    chunk_vectors = np.ascontiguousarray(
        np.asarray(embedder.encode_texts(deduped), dtype="float32")
    )
    if chunk_vectors.ndim != 2 or chunk_vectors.shape[0] != len(deduped):
        raise ValueError("chunk embedding shape does not match chunk count")

    ranklists: list[list[int]] = [
        _dense_rank(embedder, chunk_vectors, q) for q in variants
    ]

    if use_bm25:
        bm25 = BM25Retriever(deduped)
        for q in variants:
            scores = bm25.scores(q)
            ranklists.append(np.argsort(-scores).tolist())

    fused = _rrf_fuse(ranklists, num_items=len(deduped), k=60)
    candidate_count = min(candidate_k, len(deduped))
    candidate_indices = np.argsort(-fused)[:candidate_count].tolist()

    if reranker is None:
        result_chunks = [deduped[i] for i in candidate_indices]
        if return_scores:
            scores = [float(fused[i]) for i in candidate_indices]
            return result_chunks, scores
        return result_chunks

    candidate_chunks = [deduped[i] for i in candidate_indices]
    rerank_scores = np.asarray(
        reranker.score(question, candidate_chunks), dtype="float32"
    )
    if rerank_scores.shape[0] != len(candidate_chunks):
        raise ValueError("reranker score shape does not match candidate count")

    rrf_candidate_scores = np.asarray(
        [fused[i] for i in candidate_indices], dtype="float32"
    )
    blended = (
        (1.0 - rerank_alpha) * normalize_scores(rrf_candidate_scores)
        + rerank_alpha * normalize_scores(rerank_scores)
    )
    order = np.argsort(-blended).tolist()
    ordered_chunks = [candidate_chunks[i] for i in order]
    if return_scores:
        ordered_scores = [float(blended[i]) for i in order]
        return ordered_chunks, ordered_scores
    return ordered_chunks
