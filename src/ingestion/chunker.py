"""Page-aware recursive text chunking.

Chunks never cross page boundaries, so each chunk maps to exactly one
(document, page) pair and citations stay accurate.
"""

from __future__ import annotations

from dataclasses import dataclass

from .loader import Page

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with its source location."""

    chunk_id: str
    document: str
    page_number: int
    text: str


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Recursively split text, preferring paragraph/sentence boundaries."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    for sep in SEPARATORS:
        if sep and sep in text:
            parts = text.split(sep)
            break
    else:
        parts = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep if current else ''}{part}" if sep else current + part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            # Carry a tail of the previous chunk for context continuity.
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail}{sep if tail else ''}{part}" if tail else part
            # A single part larger than chunk_size is split hard.
            while len(current) > chunk_size:
                chunks.append(current[:chunk_size].strip())
                current = current[chunk_size - overlap :]
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Turn pages into overlapping chunks without crossing page boundaries."""
    chunks: list[Chunk] = []
    for page in pages:
        for j, piece in enumerate(_split_text(page.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.document}:p{page.page_number}:c{j}",
                    document=page.document,
                    page_number=page.page_number,
                    text=piece,
                )
            )
    return chunks
