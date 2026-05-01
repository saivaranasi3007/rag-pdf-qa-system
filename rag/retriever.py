"""
Retriever: turn a question into the most relevant chunks.

The retriever's job is small but important: embed the question with the
*same* model used to embed the chunks (different models = different
vector spaces = nonsense comparisons), then ask the vector store for
the top-k most similar chunks.

We also expose a low-confidence signal. If the best matching chunk has
a similarity score below MIN_RELEVANT_SCORE, the question is probably
unrelated to the document, and the generator can short-circuit instead
of hallucinating an answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from rag.vector_store import SearchResult, VectorStore

# Cosine similarity threshold below which we treat results as irrelevant.
# Chosen empirically: with all-MiniLM-L6-v2 on PDF chunks, scores above
# ~0.3 usually mean topical overlap. Below that, retrieval is mostly noise.
MIN_RELEVANT_SCORE = 0.25


@dataclass
class RetrievalOutput:
    results: List[SearchResult]
    is_relevant: bool  # False if even the top hit is below the threshold


class Retriever:
    def __init__(self, vector_store: VectorStore, k: int = 4):
        self.vector_store = vector_store
        self.k = k

    def retrieve(self, question: str) -> RetrievalOutput:
        results = self.vector_store.search(question, k=self.k)
        is_relevant = bool(results) and results[0].score >= MIN_RELEVANT_SCORE
        return RetrievalOutput(results=results, is_relevant=is_relevant)
