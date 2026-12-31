"""Tests for the BM25Retriever wrapper."""
import numpy as np
import pytest

from bm25 import BM25Retriever, tokenize


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Hello, World 123!") == ["hello", "world", "123"]


def test_tokenize_empty_string_returns_empty_list():
    assert tokenize("   ") == []


def test_retriever_rejects_empty_chunks():
    with pytest.raises(ValueError):
        BM25Retriever([])


def test_scores_shape_matches_chunks():
    retriever = BM25Retriever(["alpha beta", "gamma delta", "alpha gamma"])
    scores = retriever.scores("alpha")
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (3,)


def test_scores_ranks_relevant_chunk_highest():
    chunks = [
        "we studied alpha particles in depth",
        "beta decay results were tabulated",
        "gamma ray observations from the telescope",
    ]
    retriever = BM25Retriever(chunks)
    scores = retriever.scores("alpha particles")
    assert int(scores.argmax()) == 0


def test_empty_query_returns_all_zero_scores():
    retriever = BM25Retriever(["a b c"])
    scores = retriever.scores("   ")
    assert scores.tolist() == [0.0]
