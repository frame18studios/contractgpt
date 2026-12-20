"""Evaluate ContractGPT on the official CUAD test split.

Usage:
    python evaluate.py --limit 200
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.cuad import load_cuad
from src.evaluation.metrics import contains_gold
from src.evaluation.qa_metrics import exact_match, token_f1
from src.generation.answer import ExtractiveAnswerer
from src.generation.generate import generate_answer, load_contract_gpt, load_span_model, predict_span
from src.ingestion.chunker import chunk_pages
from src.ingestion.loader import Page
from src.retrieval.pipeline import RetrievalConfig, RetrievalPipeline

TEST_PATH = Path("data/raw/cuad/test.json")
CONTEXT_CHARS = 2400


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200, help="max test questions")
    parser.add_argument("--k", type=int, default=3, help="retrieved chunks per question")
    parser.add_argument("--out", default="artifacts/eval_results.json")
    parser.add_argument("--greedy", action="store_true", help="use greedy decoding")
    parser.add_argument("--no-span", action="store_true", help="skip the span extractor")
    args = parser.parse_args()

    contracts, examples = load_cuad(TEST_PATH)
    examples = examples[: args.limit]
    print(f"Evaluating on {len(examples)} questions", flush=True)

    model, tokenizer, device = load_contract_gpt()
    answerer = ExtractiveAnswerer()
    try:
        span_model, span_tokenizer, span_device = load_span_model()
    except Exception:  # noqa: BLE001 - span model is optional
        span_model = None
    if args.no_span:
        span_model = None

    # One TF-IDF index per contract, built from page-aware chunks.
    indexes: dict[str, RetrievalPipeline] = {}
    for contract in contracts:
        if contract.title not in {e.contract for e in examples}:
            continue
        pages = [Page(document=contract.title, page_number=1, text=contract.text)]
        chunks = chunk_pages(pages, chunk_size=1024)
        pipeline = RetrievalPipeline(RetrievalConfig(top_k=args.k))
        pipeline.build(chunks)
        indexes[contract.title] = pipeline

    gpt_em, gpt_f1, base_em, base_f1, span_em, span_f1, recall = [], [], [], [], [], [], []
    per_question: list[dict] = []
    for i, ex in enumerate(examples):
        pipeline = indexes.get(ex.contract)
        retrieved = pipeline.search(ex.question) if pipeline else []
        context = "\n".join(c.text for c, _ in retrieved)[:CONTEXT_CHARS] or ex.context[:CONTEXT_CHARS]
        recall.append(float(contains_gold(context, [ex.answer])))

        prediction = generate_answer(
            model,
            tokenizer,
            ex.question,
            context,
            device,
            temperature=0.1 if args.greedy else 0.2,
            top_k=1 if args.greedy else 20,
        )
        baseline = answerer.answer(ex.question, retrieved).text if retrieved else ""
        span_prediction = (
            predict_span(span_model, span_tokenizer, ex.question, context, span_device)
            if span_model is not None
            else ""
        )

        gpt_em.append(exact_match(prediction, ex.answer))
        gpt_f1.append(token_f1(prediction, ex.answer))
        base_em.append(exact_match(baseline, ex.answer))
        base_f1.append(token_f1(baseline, ex.answer))
        span_em.append(exact_match(span_prediction, ex.answer))
        span_f1.append(token_f1(span_prediction, ex.answer))
        per_question.append(
            {
                "question": ex.question,
                "gold": ex.answer,
                "gpt": prediction,
                "span": span_prediction,
                "baseline": baseline,
            }
        )
        if i % 20 == 0:
            print(
                f"[{i}/{len(examples)}] gpt_f1={gpt_f1[-1]:.2f} "
                f"baseline_f1={base_f1[-1]:.2f} | {ex.question[:60]}",
                flush=True,
            )

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    results = {
        "n": len(examples),
        "retrieval_recall": mean(recall),
        "contract_gpt": {"em": mean(gpt_em), "f1": mean(gpt_f1)},
        "span_extractor": {"em": mean(span_em), "f1": mean(span_f1)},
        "extractive_baseline": {"em": mean(base_em), "f1": mean(base_f1)},
        "per_question": per_question,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(
        json.dumps(
            {
                k: results[k]
                for k in (
                    "n",
                    "retrieval_recall",
                    "contract_gpt",
                    "span_extractor",
                    "extractive_baseline",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
