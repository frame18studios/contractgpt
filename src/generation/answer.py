"""Extractive answers: pick the most relevant sentences and cite them.

No generative model is used. Answers are sentences taken verbatim from the
source documents, ranked with TF-IDF cosine similarity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..ingestion.chunker import Chunk

_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n+")


@dataclass(frozen=True)
class Citation:
    document: str
    page_number: int
    snippet: str
    score: float


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    citations: list[Citation]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if len(s.strip()) > 20]


class ExtractiveAnswerer:
    """Ranks sentences against the question with TF-IDF."""

    def __init__(self, top_sentences: int = 3):
        self.top_sentences = top_sentences

    def answer(self, question: str, retrieved: list[tuple[Chunk, float]]) -> Answer:
        candidates: list[tuple[str, Chunk]] = []
        seen: set[str] = set()
        for chunk, _ in retrieved:
            for sentence in split_sentences(chunk.text):
                if sentence not in seen:
                    seen.add(sentence)
                    candidates.append((sentence, chunk))

        if not candidates:
            return Answer(question, "No relevant passage found.", [])

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        try:
            matrix = vectorizer.fit_transform([s for s, _ in candidates])
            scores = linear_kernel(vectorizer.transform([question]), matrix).ravel()
        except ValueError:
            # Question shares no vocabulary with the candidates.
            scores = [0.0] * len(candidates)

        order = scores.argsort()[::-1][: self.top_sentences]
        citations = [
            Citation(
                document=candidates[i][1].document,
                page_number=candidates[i][1].page_number,
                snippet=candidates[i][0],
                score=float(scores[i]),
            )
            for i in order
        ]
        return Answer(question, " ".join(c.snippet for c in citations), citations)
