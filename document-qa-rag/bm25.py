"""BM25 retriever wrapper.

Thin layer over `rank_bm25.BM25Okapi` that owns tokenization and returns
scores aligned with the input chunk list.
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercased alphanumeric tokens; punctuation-free."""
    return [token.lower() for token in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """Per-paper BM25 index. One instance per paper (per-paper vector store only)."""

    def __init__(self, chunks: list[str]) -> None:
        if not chunks:
            raise ValueError("chunks must be non-empty")
        self._tokenised = [tokenize(chunk) for chunk in chunks]
        self._index = BM25Okapi(self._tokenised)
        self._size = len(chunks)

    def scores(self, query: str) -> np.ndarray:
        """Return a float32 array of BM25 scores, one per chunk."""
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(self._size, dtype="float32")
        return np.asarray(self._index.get_scores(tokens), dtype="float32")
