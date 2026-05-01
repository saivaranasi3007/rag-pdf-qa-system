"""
Generator: ask the LLM to answer a question using only the retrieved chunks.

The hardest part of RAG isn't the retrieval. It's stopping the LLM from
ignoring the retrieved context and answering from its training data
(which is how RAG systems hallucinate "confidently"). The system prompt
below addresses that head-on:

    1. The model is told to use ONLY the provided context.
    2. The model is given explicit permission to say "I don't know" --
       LLMs are trained to be helpful and will invent answers unless
       you tell them not to.
    3. The model is asked to cite which sources it used, by index. This
       is both useful for the UI and a soft anti-hallucination signal:
       if the model can't point to a source, the answer is suspect.
    4. Sources are formatted with clear boundaries and labels, so the
       model can reference them as "Source 1", "Source 2", etc.

We use Groq because it's fast and free at low volume. Llama 3 8B is
plenty for grounded extraction. If we ever need a stronger model we
can swap to llama3-70b-8192 by changing the env var.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from groq import Groq

from rag.vector_store import SearchResult


SYSTEM_PROMPT = """You are a careful question-answering assistant. \
You answer questions using ONLY the sources provided to you in the user message.

Rules you must follow:
1. If the answer cannot be found in the sources, say exactly:
   "I couldn't find an answer to that in the document."
   Do not guess. Do not use outside knowledge.
2. Quote or paraphrase tightly from the sources. Do not embellish.
3. At the end of your answer, on a new line, write:
   Sources used: <comma-separated source numbers, e.g. 1, 3>
   Only list sources you actually drew from.
4. Keep answers concise. If the user asks for detail, expand; otherwise be brief."""


NO_CONTEXT_FALLBACK = (
    "I couldn't find anything relevant to that question in the document. "
    "Try rephrasing, or check that your question is about the uploaded PDF."
)


@dataclass
class Generation:
    answer: str
    sources: List[SearchResult]  # the chunks we passed as context


def _format_sources(results: List[SearchResult]) -> str:
    """Render retrieved chunks as a numbered list the LLM can refer to."""
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[Source {i} | page {r.chunk.page_number}]\n{r.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class Generator:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self.client = Groq(api_key=key)

    def generate(
        self, question: str, results: List[SearchResult]
    ) -> Generation:
        if not results:
            return Generation(answer=NO_CONTEXT_FALLBACK, sources=[])

        user_message = (
            f"Sources:\n\n{_format_sources(results)}\n\n"
            f"Question: {question}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            # Low temperature: we want deterministic, grounded answers,
            # not creative ones.
            temperature=0.1,
            max_tokens=600,
        )
        answer = response.choices[0].message.content.strip()
        return Generation(answer=answer, sources=results)
