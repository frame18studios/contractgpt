"""Dev utility: inspect ContractGPT's next-token distribution on one example."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.cuad import load_cuad, window_context
from src.generation.generate import build_prompt, load_contract_gpt


def main() -> None:
    model, tokenizer, device = load_contract_gpt()
    _, examples = load_cuad("data/raw/cuad/train_separate_questions.json")
    ex = examples[0]
    context = window_context(ex.context, ex.answer_start, ex.answer)
    prompt = build_prompt(ex.question, context)
    ids = tokenizer.encode(prompt)[-400:]
    x = torch.tensor([ids], device=device)

    with torch.no_grad():
        logits, _ = model(x)
    probs = torch.softmax(logits[0, -1], dim=-1)
    top = torch.topk(probs, 10)
    print("TOP NEXT TOKENS after prompt:")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {p:.3f}  id={i:5d}  {tokenizer.decode([i])!r}")

    print("\nGOLD:", repr(ex.answer[:120]))
    out = model.generate(x, max_new_tokens=40, temperature=0.2, top_k=20, eos_id=tokenizer.eos_id)
    print("GREEDY-ish GEN:", repr(tokenizer.decode(out[0, len(ids):].tolist())))


if __name__ == "__main__":
    main()
