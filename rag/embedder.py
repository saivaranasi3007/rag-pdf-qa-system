"""
Embedding model wrapper.

An embedding model converts text into a fixed-size vector of numbers.
The trick is that the model was trained so that texts with similar
meaning land close together in vector space, even when they share no
words. That's what makes semantic search possible: instead of keyword
matching, we measure distance between meaning vectors.

We use sentence-transformers/all-MiniLM-L6-v2 because:
    - it's small (~80MB) and runs on CPU
    - it produces 384-dim vectors, fast to compare in FAISS
    - it's free, with no API key, no rate limits, no cost-per-query
    - it's a strong general-purpose retriever for English text

This wrapper exists so the rest of the codebase doesn't depend
directly on sentence-transformers. If we ever swap models (e.g. to
OpenAI embeddings or a multilingual model), only this file changes.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> SentenceTransformer:
    # Cached so we don't reload the model (and re-download it) on every call.
    return SentenceTransformer(model_name)


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model = _load_model(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a list of chunks. Returns shape (n, dim) float32 array."""
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        vectors = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            # Normalize so we can use inner-product as cosine similarity.
            # FAISS's IndexFlatIP + normalized vectors == cosine search.
            normalize_embeddings=True,
        )
        return vectors.astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query. Returns shape (1, dim) float32 array."""
        return self.embed_documents([text])
