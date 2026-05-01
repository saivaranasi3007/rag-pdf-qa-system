"""
Text chunking with overlap.

Why we chunk at all:
    Embedding a whole document into one vector loses meaning. The vector
    becomes the "average" of every topic in the doc, and semantic search
    can't tell them apart. Smaller chunks give us specific, focused vectors
    that are actually useful at retrieval time.

Why we overlap chunks:
    If we split text at fixed boundaries with no overlap, an answer that
    happens to sit on a chunk boundary gets cut in half. The chunk before
    has the question, the chunk after has the answer, and neither chunk
    on its own is useful to the retriever. By overlapping, every sentence
    appears in (typically) two adjacent chunks, so context is preserved
    around the seams.

We use LangChain's RecursiveCharacterTextSplitter because it tries
paragraph breaks first, then sentences, then words, before resorting to
hard mid-word splits. That gives us cleaner chunks than naive slicing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.ingestion import Page

# These are character counts, not token counts. The rule of thumb is
# ~4 characters per token for English, so 2000 chars ≈ 500 tokens and
# 200 chars overlap ≈ 50 tokens, matching the spec.
CHUNK_SIZE_CHARS = 2000
CHUNK_OVERLAP_CHARS = 200


@dataclass
class Chunk:
    text: str
    page_number: int  # the page this chunk started on, used for citations
    chunk_index: int  # position of this chunk in the document, 0-indexed


def chunk_pages(pages: List[Page]) -> List[Chunk]:
    """Split a list of Pages into overlapping Chunks.

    We chunk page-by-page rather than concatenating the whole document
    first. That way every chunk knows which page it came from, and we
    can show the user a real page number when we cite a source.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
        # Try these separators in order. Paragraph break is best, then
        # newline, then sentence-end, then word, then character.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: List[Chunk] = []
    running_index = 0
    for page in pages:
        if not page.text:
            continue
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    page_number=page.page_number,
                    chunk_index=running_index,
                )
            )
            running_index += 1

    return chunks
