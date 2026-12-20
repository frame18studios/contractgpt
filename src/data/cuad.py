"""CUAD loading: contracts, questions and annotated answer spans."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QAExample:
    contract: str
    question: str
    answer: str
    answer_start: int
    context: str


@dataclass(frozen=True)
class Contract:
    title: str
    text: str


def load_cuad(path: str | Path) -> tuple[list[Contract], list[QAExample]]:
    """Read a CUAD SQuAD-style JSON file into contracts and QA examples."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    contracts: list[Contract] = []
    examples: list[QAExample] = []
    for document in payload["data"]:
        title = document["title"]
        for paragraph in document["paragraphs"]:
            context = paragraph["context"]
            contracts.append(Contract(title=title, text=context))
            for qa in paragraph["qas"]:
                if not qa.get("answers"):
                    continue
                first = qa["answers"][0]
                examples.append(
                    QAExample(
                        contract=title,
                        question=qa["question"],
                        answer=first["text"],
                        answer_start=first["answer_start"],
                        context=context,
                    )
                )
    return contracts, examples


def window_context(context: str, answer_start: int, answer: str, max_chars: int = 1400) -> str:
    """Keep a window of context around the answer so sequences stay short."""
    half = max_chars // 2
    start = max(0, answer_start - half)
    end = min(len(context), answer_start + len(answer) + half)
    return context[start:end]
