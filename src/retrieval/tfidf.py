"""TF-IDF index over document chunks (scikit-learn)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..ingestion.chunker import Chunk


class TfidfIndex:
    """Sparse TF-IDF index with cosine-similarity search."""

    def __init__(
        self,
        analyzer: str = "word",
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        min_df: int = 1,
        stop_words: str | None = "english",
    ):
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            min_df=min_df,
            stop_words=stop_words,
            lowercase=True,
        )
        self.chunks: list[Chunk] = []
        self.matrix = None

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 8) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores: np.ndarray = linear_kernel(query_vec, self.matrix).ravel()
        top = scores.argsort()[::-1][: min(k, len(scores))]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "chunks": self.chunks, "matrix": self.matrix}, f)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfIndex":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls()
        obj.vectorizer = state["vectorizer"]
        obj.chunks = state["chunks"]
        obj.matrix = state["matrix"]
        return obj
