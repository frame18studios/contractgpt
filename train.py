"""Train ContractGPT from scratch: tokenizer, pretraining and QA fine-tuning.

Usage:
    python train.py --stage tokenizer
    python train.py --stage pretrain
    python train.py --stage finetune
    python train.py --stage all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.cuad import load_cuad
from src.tokenizer.bpe import BPETokenizer

DATA_DIR = Path("data/raw/cuad")
ARTIFACTS = Path("artifacts")
TOKENIZER_PATH = ARTIFACTS / "tokenizer.json"

VOCAB_SIZE = 8192
BLOCK_SIZE = 1024
MODEL_CONFIG = dict(n_layer=8, n_head=8, n_embd=384, block_size=BLOCK_SIZE, dropout=0.1)


def stage_tokenizer() -> BPETokenizer:
    contracts, _ = load_cuad(DATA_DIR / "CUADv1.json")
    print(f"Training BPE on {len(contracts)} contracts...", flush=True)
    tokenizer = BPETokenizer.train([c.text for c in contracts], vocab_size=VOCAB_SIZE)
    tokenizer.save(TOKENIZER_PATH)
    print(f"Tokenizer saved: vocab_size={tokenizer.vocab_size}", flush=True)
    return tokenizer


def stage_pretrain(tokenizer: BPETokenizer, steps: int):
    from src.data.dataset import TokenizedCorpus
    from src.model.gpt import GPT, GPTConfig
    from src.training.trainer import TrainConfig, pretrain, save_checkpoint

    # Pretrain only on contracts from the official training split so the test
    # contracts stay unseen.
    train_contracts, _ = load_cuad(DATA_DIR / "train_separate_questions.json")
    seen: set[str] = set()
    texts: list[str] = []
    for contract in train_contracts:
        if contract.title not in seen:
            seen.add(contract.title)
            texts.append(contract.text)
    corpus = TokenizedCorpus(tokenizer, texts)
    print(f"Corpus: {len(corpus)} tokens from {len(texts)} contracts", flush=True)

    model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, **MODEL_CONFIG))
    print(f"Parameters: {model.num_params() / 1e6:.2f}M", flush=True)

    cfg = TrainConfig(max_steps=steps, batch_size=6, grad_accum=4, lr=3e-4)
    history = pretrain(model, corpus, cfg, block_size=BLOCK_SIZE)
    (ARTIFACTS / "pretrain_history.json").write_text(json.dumps(history))
    save_checkpoint(model, tokenizer, ARTIFACTS, "pretrained.pt")
    return model


def retrieval_matched_examples(examples, contracts, context_chars: int = 1000):
    """Keep examples whose answer is found by TF-IDF retrieval, using that context.

    This matches the distribution the model sees at inference time.
    """
    from src.data.cuad import QAExample
    from src.evaluation.metrics import contains_gold
    from src.ingestion.chunker import chunk_pages
    from src.ingestion.loader import Page
    from src.retrieval.pipeline import RetrievalConfig, RetrievalPipeline

    texts: dict[str, str] = {}
    for contract in contracts:
        texts.setdefault(contract.title, contract.text)
    pipelines: dict[str, RetrievalPipeline] = {}
    for title, text in texts.items():
        pipeline = RetrievalPipeline(RetrievalConfig(top_k=3))
        pipeline.build(chunk_pages([Page(document=title, page_number=1, text=text)], chunk_size=512))
        pipelines[title] = pipeline

    adapted = []
    for ex in examples:
        pipeline = pipelines.get(ex.contract)
        if pipeline is None:
            continue
        context = "\n".join(c.text for c, _ in pipeline.search(ex.question))[:context_chars]
        if not contains_gold(context, [ex.answer]):
            continue
        position = context.find(ex.answer)
        adapted.append(
            QAExample(
                contract=ex.contract,
                question=ex.question,
                answer=ex.answer,
                answer_start=position,
                context=context,
            )
        )
    return adapted


def stage_finetune(tokenizer: BPETokenizer, epochs: int, retrieved: bool = False):
    from src.data.dataset import QADataset
    from src.model.gpt import GPT, GPTConfig
    from src.training.trainer import TrainConfig, finetune, load_checkpoint, save_checkpoint

    contracts, examples = load_cuad(DATA_DIR / "train_separate_questions.json")
    if retrieved:
        examples = retrieval_matched_examples(examples, contracts)
        print(f"Retrieval-matched examples: {len(examples)}", flush=True)

    pretrained = ARTIFACTS / "pretrained.pt"
    if pretrained.exists():
        model = load_checkpoint(pretrained)[0]
    else:
        model = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, **MODEL_CONFIG))

    dataset = QADataset(tokenizer, examples, block_size=model.config.block_size)
    print(f"QA examples: {len(dataset)}", flush=True)

    cfg = TrainConfig(epochs=epochs, batch_size=6, grad_accum=4, lr=1e-4, warmup_steps=100)
    history = finetune(model, dataset, tokenizer, cfg)
    (ARTIFACTS / "finetune_history.json").write_text(json.dumps(history))
    save_checkpoint(model, tokenizer, ARTIFACTS, "model.pt")
    return model


def stage_span(tokenizer: BPETokenizer, epochs: int):
    from src.data.dataset import SpanQADataset
    from src.model.gpt import GPT, GPTConfig
    from src.model.span_qa import SpanQAModel
    from src.training.trainer import (
        TrainConfig,
        load_checkpoint,
        save_span_checkpoint,
        train_span_qa,
    )

    pretrained = ARTIFACTS / "pretrained.pt"
    if pretrained.exists():
        backbone = load_checkpoint(pretrained)[0]
    else:
        backbone = GPT(GPTConfig(vocab_size=tokenizer.vocab_size, **MODEL_CONFIG))
    print(f"Backbone context: {backbone.config.block_size}", flush=True)

    _, examples = load_cuad(DATA_DIR / "train_separate_questions.json")
    dataset = SpanQADataset(tokenizer, examples, block_size=backbone.config.block_size)
    print(f"Span examples: {len(dataset)}", flush=True)

    model = SpanQAModel(backbone)
    cfg = TrainConfig(epochs=epochs, batch_size=6, grad_accum=4, lr=1e-4, warmup_steps=100)
    history = train_span_qa(model, dataset, tokenizer, cfg)
    (ARTIFACTS / "span_history.json").write_text(json.dumps(history))
    save_span_checkpoint(model, tokenizer, ARTIFACTS)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["tokenizer", "pretrain", "finetune", "span", "all"], default="all"
    )
    parser.add_argument("--pretrain-steps", type=int, default=2000)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument(
        "--retrieved-context",
        action="store_true",
        help="fine-tune on TF-IDF retrieved contexts (matches inference)",
    )
    parser.add_argument("--span-epochs", type=int, default=3)
    args = parser.parse_args()

    if args.stage != "tokenizer":
        import torch

        torch.manual_seed(42)

    if args.stage in {"tokenizer", "all"}:
        tokenizer = stage_tokenizer()
    else:
        tokenizer = BPETokenizer.load(TOKENIZER_PATH)
    if args.stage in {"pretrain", "all"}:
        stage_pretrain(tokenizer, args.pretrain_steps)
    if args.stage in {"finetune", "all"}:
        stage_finetune(tokenizer, args.finetune_epochs, retrieved=args.retrieved_context)
    if args.stage in {"span", "all"}:
        stage_span(tokenizer, args.span_epochs)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
