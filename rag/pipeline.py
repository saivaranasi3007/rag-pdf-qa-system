"""
Pipeline: wire the seven RAG stages into one object.

There are two operations the rest of the app cares about:

    ingest(pdf_path):
        Stages 1-4. Read the PDF, chunk it, embed the chunks, and load
        them into the FAISS index. This is the slow setup step, run
        once per uploaded document.

    ask(question):
        Stages 5-7. Embed the question, retrieve top-k chunks, and ask
        the LLM to answer using only those chunks. This is the fast
        per-question loop.

Splitting it this way matches how the UI uses the pipeline: one upload,
then many questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from rag.chunker import Chunk, chunk_pages
from rag.embedder import Embedder
from rag.generator import NO_CONTEXT_FALLBACK, Generation, Generator
from rag.ingestion import ScannedPDFError, load_pdf
from rag.retriever import Retriever
from rag.vector_store import SearchResult, VectorStore


@dataclass
class IngestionReport:
    num_pages: int
    num_chunks: int


@dataclass
class Answer:
    text: str
    sources: List[SearchResult]


class RAGPipeline:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        generator: Optional[Generator] = None,
        top_k: int = 4,
    ):
        self.embedder = embedder or Embedder()
        self.generator = generator or Generator()
        self.top_k = top_k

        # These are populated by ingest() and reset by reset().
        self.vector_store: Optional[VectorStore] = None
        self.retriever: Optional[Retriever] = None
        self.chunks: List[Chunk] = []

    def ingest(self, pdf_path: str | Path) -> IngestionReport:
        """Run stages 1-4 on a PDF: load, chunk, embed, index."""
        pages = load_pdf(pdf_path)  # may raise ScannedPDFError
        chunks = chunk_pages(pages)

        if not chunks:
            # The PDF had pages but they were all whitespace/empty after
            # extraction. Treat this the same as a scanned PDF.
            raise ScannedPDFError(
                "The PDF was loaded but contained no usable text after extraction."
            )

        store = VectorStore(self.embedder)
        store.add(chunks)

        self.vector_store = store
        self.retriever = Retriever(store, k=self.top_k)
        self.chunks = chunks

        return IngestionReport(num_pages=len(pages), num_chunks=len(chunks))

    def ask(self, question: str) -> Answer:
        """Run stages 5-7 on a question: retrieve, generate, return."""
        if self.retriever is None:
            raise RuntimeError("No document ingested yet. Call ingest() first.")

        question = question.strip()
        if not question:
            return Answer(text="Please enter a question.", sources=[])

        retrieved = self.retriever.retrieve(question)

        # If the top match is below the relevance threshold, the question
        # is probably unrelated to the document. Skip the LLM entirely
        # rather than risk a hallucinated answer.
        if not retrieved.is_relevant:
            return Answer(text=NO_CONTEXT_FALLBACK, sources=[])

        generation: Generation = self.generator.generate(
            question, retrieved.results
        )
        return Answer(text=generation.answer, sources=generation.sources)

    def reset(self) -> None:
        """Drop the current document so a new one can be ingested."""
        self.vector_store = None
        self.retriever = None
        self.chunks = []

    @property
    def is_ready(self) -> bool:
        return self.retriever is not None
