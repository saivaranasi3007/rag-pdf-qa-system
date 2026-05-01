"""
FAISS-backed vector store.

FAISS gives us fast similarity search over a set of vectors. For a single
PDF (a few hundred to maybe a few thousand chunks), an exact-search index
is the right call: zero tuning, perfect recall, fast enough.

We use IndexFlatIP (inner product). Combined with vectors normalized to
unit length, inner product is mathematically equivalent to cosine
similarity, which is the conventional metric for semantic search.

This class owns the FAISS index AND the parallel list of Chunk metadata.
FAISS only knows about vectors and integer IDs; we need the metadata
list to translate "result index 7" back into "chunk 7, which came from
page 12 of the document."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import faiss
import numpy as np

from rag.chunker import Chunk
from rag.embedder import Embedder


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]; higher is more similar


class VectorStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.index = faiss.IndexFlatIP(embedder.dim)
        self.chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> List[SearchResult]:
        if self.index.ntotal == 0:
            return []
        # Don't try to return more results than we actually have.
        k = min(k, self.index.ntotal)
        q_vec = self.embedder.embed_query(query)
        scores, indices = self.index.search(q_vec, k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 to pad if k > available
                continue
            results.append(
                SearchResult(chunk=self.chunks[int(idx)], score=float(score))
            )
        return results

    def __len__(self) -> int:
        return self.index.ntotal
