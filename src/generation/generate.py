"""Answer generation with the trained ContractGPT."""

from __future__ import annotations

from pathlib import Path

import torch

from ..model.gpt import GPT, GPTConfig
from ..model.span_qa import SpanQAModel
from ..tokenizer.bpe import BPETokenizer
from ..training.trainer import get_device, load_checkpoint

ARTIFACTS = Path("artifacts")


def load_contract_gpt(
    artifacts: str | Path = ARTIFACTS, device: str | None = None
) -> tuple[GPT, BPETokenizer, str]:
    artifacts = Path(artifacts)
    model, _ = load_checkpoint(artifacts / "model.pt")
    tokenizer = BPETokenizer.load(artifacts / "tokenizer.json")
    device = device or get_device()
    model.to(device).eval()
    return model, tokenizer, device


def build_prompt(question: str, context: str) -> str:
    return f"Q: {question}\nC: {context}\nA:"


def load_span_model(
    artifacts: str | Path = ARTIFACTS, device: str | None = None
) -> tuple[SpanQAModel, BPETokenizer, str]:
    artifacts = Path(artifacts)
    payload = torch.load(artifacts / "span_model.pt", map_location="cpu", weights_only=False)
    backbone = GPT(GPTConfig(**payload["config"]))
    model = SpanQAModel(backbone)
    model.load_state_dict(payload["model_state"])
    tokenizer = BPETokenizer.load(artifacts / "tokenizer.json")
    device = device or get_device()
    model.to(device).eval()
    return model, tokenizer, device


@torch.no_grad()
def predict_span(
    model: SpanQAModel,
    tokenizer: BPETokenizer,
    question: str,
    context: str,
    device: str = "cpu",
    max_answer_tokens: int = 32,
    candidates: int = 10,
) -> str:
    """Return the highest-scoring valid start/end span from the context."""
    prefix = f"Q: {question}\nC: "
    ids, _ = tokenizer.encode_with_offsets(prefix + context + "\nA:")
    ids = ids[: model.backbone.config.block_size]
    context_start = len(tokenizer.encode(prefix))
    x = torch.tensor([ids], dtype=torch.long, device=device)
    (start_logits, end_logits), _ = model(x)
    start_probs = torch.softmax(start_logits[0], dim=-1)
    end_probs = torch.softmax(end_logits[0], dim=-1)

    n = min(candidates, len(ids))
    best_score, best_start, best_end = -1.0, 0, 0
    for s in torch.topk(start_probs, n).indices.tolist():
        if s < context_start:
            continue
        for e in torch.topk(end_probs, n).indices.tolist():
            if e >= s and e - s < max_answer_tokens:
                score = start_probs[s].item() * end_probs[e].item()
                if score > best_score:
                    best_score, best_start, best_end = score, s, e
    return tokenizer.decode(ids[best_start : best_end + 1]).strip()


@torch.no_grad()
def generate_answer(
    model: GPT,
    tokenizer: BPETokenizer,
    question: str,
    context: str,
    device: str = "cpu",
    max_new_tokens: int = 48,
    temperature: float = 0.2,
    top_k: int = 20,
) -> str:
    prefix = tokenizer.encode(f"Q: {question}\nC: ")
    suffix = tokenizer.encode("\nA:")
    budget = model.config.block_size - max_new_tokens - len(prefix) - len(suffix)
    context_ids = tokenizer.encode(context)[: max(0, budget)]  # keep the best-ranked text
    prompt_ids = prefix + context_ids + suffix
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=tokenizer.eos_id,
    )
    text = tokenizer.decode(out[0, len(prompt_ids) :].tolist())
    for stop in ("\nQ:", "\nC:", "\nA:"):
        text = text.split(stop)[0]
    return text.strip()
