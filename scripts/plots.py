"""Generate report figures from training histories and evaluation results.

Usage:
    python scripts/plots.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ARTIFACTS = Path("artifacts")
FIGURES = ARTIFACTS / "figures"


def smooth(values: list[float], window: int = 20) -> list[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def plot_history(name: str, title: str) -> None:
    path = ARTIFACTS / f"{name}_history.json"
    if not path.exists():
        return
    history = json.loads(path.read_text())
    plt.figure(figsize=(8, 4))
    plt.plot(history, alpha=0.3, label="raw")
    plt.plot(smooth(history), label="smoothed")
    plt.xlabel("logging step")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}_loss.png"
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


def plot_eval() -> None:
    path = ARTIFACTS / "eval_results.json"
    if not path.exists():
        return
    results = json.loads(path.read_text())
    systems = ["contract_gpt", "span_extractor", "extractive_baseline"]
    labels = ["ContractGPT", "Span extractor", "Extractive baseline"]
    systems = [s for s in systems if s in results]
    labels = labels[: len(systems)]
    em = [results[s]["em"] for s in systems]
    f1 = [results[s]["f1"] for s in systems]

    x = range(len(systems))
    plt.figure(figsize=(7, 4))
    plt.bar([i - 0.2 for i in x], em, width=0.4, label="EM")
    plt.bar([i + 0.2 for i in x], f1, width=0.4, label="F1")
    plt.xticks(list(x), labels)
    plt.ylabel("score")
    plt.title(f"QA on CUAD test split (n={results['n']})")
    plt.legend()
    plt.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "eval_comparison.png"
    plt.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    plot_history("pretrain", "Pretraining loss on CUAD contracts")
    plot_history("finetune", "QA fine-tuning loss")
    plot_history("span", "Span-extraction training loss")
    plot_eval()
