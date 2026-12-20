"""Retrieval pipeline built on TF-IDF – no pretrained models."""

from __future__ import annotations

from dataclasses import dataclass

from ..ingestion.chunker import Chunk
from .tfidf import TfidfIndex


@dataclass
class RetrievalConfig:
    analyzer: str = "word"  # "word" | "char_wb"
    ngram_max: int = 2
    sublinear_tf: bool = True
    top_k: int = 8

    @property
    def name(self) -> str:
        return f"tfidf-{self.analyzer}-1-{self.ngram_max}" + ("-sub" if self.sublinear_tf else "")


class RetrievalPipeline:
    """Builds a TF-IDF index from chunks and answers search queries."""

    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or RetrievalConfig()
        self.index = TfidfIndex(
            analyzer=self.config.analyzer,
            ngram_range=(1, self.config.ngram_max),
            sublinear_tf=self.config.sublinear_tf,
        )
        self._built = False

    def build(self, chunks: list[Chunk]) -> None:
        self.index.build(chunks)
        self._built = True

    @property
    def chunks(self) -> list[Chunk]:
        return self.index.chunks

    def search(self, query: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        if not self._built:
            raise RuntimeError("Call build() before search()")
        return self.index.search(query, k or self.config.top_k)
