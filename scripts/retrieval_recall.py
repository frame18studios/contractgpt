"""Measure retrieval recall@k for chunk sizes and query styles (no model needed)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cuad import load_cuad
from src.evaluation.metrics import contains_gold
from src.ingestion.chunker import chunk_pages
from src.ingestion.loader import Page
from src.retrieval.pipeline import RetrievalConfig, RetrievalPipeline

TEST = Path("data/raw/cuad/test.json")
LIMIT = 100

_BOILERPLATE = re.compile(r"^(Highlight the parts.*?related to|What is the)\s*", re.IGNORECASE)


def clean_query(question: str) -> str:
    """Strip the templated boilerplate, keep the clause name."""
    match = re.search(r'related to "(.*?)"', question)
    if match:
        return match.group(1)
    return question


def main() -> None:
    contracts, examples = load_cuad(TEST)
    examples = examples[:LIMIT]
    titles = {e.contract for e in examples}

    for chunk_size in (256, 512, 1024):
        for query_style in ("raw", "clean"):
            indexes = {}
            for contract in contracts:
                if contract.title not in titles:
                    continue
                pages = [Page(document=contract.title, page_number=1, text=contract.text)]
                pipeline = RetrievalPipeline(RetrievalConfig(top_k=10))
                pipeline.build(chunk_pages(pages, chunk_size=chunk_size))
                indexes[contract.title] = pipeline

            recalls = {k: [] for k in (1, 3, 5, 8)}
            for ex in examples:
                pipeline = indexes.get(ex.contract)
                if pipeline is None:
                    continue
                query = clean_query(ex.question) if query_style == "clean" else ex.question
                retrieved = pipeline.search(query, k=10)
                for k in recalls:
                    context = "\n".join(c.text for c, _ in retrieved[:k])
                    recalls[k].append(float(contains_gold(context, [ex.answer])))
            summary = " ".join(f"r@{k}={sum(v) / len(v):.3f}" for k, v in recalls.items())
            print(f"chunk={chunk_size:4d} query={query_style:5s} | {summary}", flush=True)


if __name__ == "__main__":
    main()
