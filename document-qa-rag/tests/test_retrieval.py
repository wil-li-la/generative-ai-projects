"""Tests for the hybrid retrieve_ranked pipeline."""
import numpy as np
import pytest

from retrieval import _rrf_fuse, retrieve_ranked


class FakeEmbedder:
    """Deterministic fake: cosine with hand-picked vectors, no model load."""

    def __init__(self, chunk_vecs: dict[str, list[float]], query_vec: list[float]) -> None:
        self._chunk = chunk_vecs
        self._query = np.asarray(query_vec, dtype="float32")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self._chunk[t] for t in texts], dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        return self._query


def test_rrf_fuse_rewards_top_ranks():
    # Two ranklists over three items [0,1,2].
    fused = _rrf_fuse([[0, 1, 2], [0, 2, 1]], num_items=3, k=60)
    assert fused[0] > fused[1]
    assert fused[0] > fused[2]


def test_rrf_fuse_zero_when_item_missing_from_all_lists():
    # Item 2 is never ranked.
    fused = _rrf_fuse([[0, 1], [1, 0]], num_items=3, k=60)
    assert fused[2] == 0.0


def test_retrieve_ranked_empty_chunks_returns_placeholder():
    ranked = retrieve_ranked(
        question="q",
        chunks=[],
        embedder=FakeEmbedder({}, [1.0, 0.0]),
        reranker=None,
        use_bm25=False,
    )
    assert ranked == ["No document text available."]


def test_retrieve_ranked_dense_only_picks_most_similar_chunk():
    chunks = ["relevant alpha", "unrelated beta"]
    embedder = FakeEmbedder(
        chunk_vecs={"relevant alpha": [1.0, 0.0], "unrelated beta": [0.0, 1.0]},
        query_vec=[1.0, 0.0],
    )
    ranked = retrieve_ranked(
        question="alpha",
        chunks=chunks,
        embedder=embedder,
        reranker=None,
        use_bm25=False,
        candidate_k=2,
    )
    assert ranked[0] == "relevant alpha"


def test_retrieve_ranked_hybrid_lifts_exact_keyword_match():
    # Dense embedder scores the beta chunk worst; BM25 scores it best (exact term).
    # Expectation: BM25 should improve the position of the beta chunk relative
    # to dense-only retrieval.
    chunks = ["alpha one", "alpha two", "alpha three", "has beta here"]
    embedder = FakeEmbedder(
        chunk_vecs={
            "alpha one": [0.9, 0.0],
            "alpha two": [0.8, 0.0],
            "alpha three": [0.7, 0.0],
            "has beta here": [0.1, 0.0],
        },
        query_vec=[1.0, 0.0],
    )
    dense_only = retrieve_ranked(
        "beta", chunks, embedder, reranker=None,
        use_bm25=False, candidate_k=4,
    )
    hybrid = retrieve_ranked(
        "beta", chunks, embedder, reranker=None,
        use_bm25=True, candidate_k=4,
    )
    assert hybrid.index("has beta here") < dense_only.index("has beta here")
