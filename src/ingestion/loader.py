"""PDF / text loading with page mapping.

Every piece of text keeps its source document and page number so answers can
cite exactly where they came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pdfplumber


@dataclass(frozen=True)
class Page:
    """One page of text from a source document."""

    document: str
    page_number: int  # 1-based
    text: str


def load_pdf(path: str | Path) -> list[Page]:
    """Extract text page by page from a PDF.

    Tables are flattened to plain text; empty pages are skipped.
    """
    path = Path(path)
    pages: list[Page] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Page(document=path.name, page_number=i, text=text))
    return pages


def load_text(path: str | Path) -> list[Page]:
    """Load a plain-text contract as a single page."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return [Page(document=path.name, page_number=1, text=text)] if text.strip() else []


def load_document(path: str | Path) -> list[Page]:
    """Dispatch on file suffix."""
    path = Path(path)
    return load_pdf(path) if path.suffix.lower() == ".pdf" else load_text(path)


def load_documents(paths: list[str | Path]) -> list[Page]:
    pages: list[Page] = []
    for p in paths:
        pages.extend(load_document(p))
    return pages
