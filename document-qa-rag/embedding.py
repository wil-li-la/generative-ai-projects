"""Embedding model wrapper."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-300m"
HF_TOKEN_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")


def _load_hf_token_from_dotenv(path: str | Path = ".env") -> None:
    if any(os.environ.get(key) for key in HF_TOKEN_KEYS):
        return

    env_path = Path(path)
    if not env_path.exists():
        return

    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key not in HF_TOKEN_KEYS:
            continue
        value = value.strip().strip("\"'")
        if value:
            os.environ[key] = value
            return


class EmbeddingModel:
    """Small wrapper around sentence-transformers with normalized outputs."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        _load_hf_token_from_dotenv()
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype="float32")
        if hasattr(self.model, "encode_document"):
            vectors = self.model.encode_document(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            vectors = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        if hasattr(self.model, "encode_query"):
            vector = self.model.encode_query(
                query,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vector = np.asarray(vector, dtype="float32")
            if vector.ndim != 1:
                raise ValueError("query encoding failed")
            return vector

        vectors = self.encode_texts([query])
        if vectors.shape[0] != 1:
            raise ValueError("query encoding failed")
        return vectors[0]
