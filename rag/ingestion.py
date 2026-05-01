"""
PDF ingestion: turn a PDF file into a list of (page_number, text) tuples.

We try pypdf first because it's fast. If a page comes back empty (which
happens with weird layouts or multi-column PDFs) we retry that page with
pdfplumber, which is slower but does a better job on tricky layouts.

If every page is empty, the PDF is almost certainly a scanned image with
no text layer. We raise ScannedPDFError so the UI can tell the user to
run OCR on the file first instead of silently returning nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pdfplumber
from pypdf import PdfReader


class ScannedPDFError(Exception):
    """Raised when a PDF contains no extractable text on any page."""


@dataclass
class Page:
    page_number: int  # 1-indexed, matches what a human sees in a PDF reader
    text: str


def _extract_with_pypdf(path: Path) -> List[Page]:
    reader = PdfReader(str(path))
    pages: List[Page] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(Page(page_number=i, text=text.strip()))
    return pages


def _extract_page_with_pdfplumber(path: Path, page_index: int) -> str:
    with pdfplumber.open(str(path)) as pdf:
        if page_index >= len(pdf.pages):
            return ""
        return (pdf.pages[page_index].extract_text() or "").strip()


def load_pdf(path: str | Path) -> List[Page]:
    """Load a PDF and return one Page per page, with text extracted.

    Raises:
        FileNotFoundError: if the path doesn't exist.
        ScannedPDFError: if no page yields any text (likely a scanned PDF).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    pages = _extract_with_pypdf(path)

    # Retry empty pages with pdfplumber. Two-column papers and PDFs with
    # unusual font encodings often fail in pypdf but succeed here.
    for i, page in enumerate(pages):
        if not page.text:
            recovered = _extract_page_with_pdfplumber(path, i)
            if recovered:
                pages[i] = Page(page_number=page.page_number, text=recovered)

    if not any(p.text for p in pages):
        raise ScannedPDFError(
            "No text could be extracted from this PDF. It looks like a "
            "scanned document. Run OCR on it (e.g. with ocrmypdf) and try again."
        )

    return pages
