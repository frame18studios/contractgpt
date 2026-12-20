"""Build small, committable samples from the full CUAD download.

Reads data/raw/cuad/CUADv1.json and writes:
  - data/samples/<contract>.txt   (contract text for the app demo)
  - data/cuad_sample.json         (subset of contracts + QA annotations)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SRC = Path("data/raw/cuad/CUADv1.json")
SAMPLES = Path("data/samples")
SUBSET = Path("data/cuad_sample.json")
N_CONTRACTS = 8


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60]


def main() -> None:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    SAMPLES.mkdir(parents=True, exist_ok=True)

    chosen = payload["data"][:N_CONTRACTS]
    for document in chosen:
        title = document["title"]
        text = "\n\n".join(p["context"] for p in document["paragraphs"])
        (SAMPLES / f"{slug(title)}.txt").write_text(text, encoding="utf-8")

    SUBSET.write_text(json.dumps({"version": payload.get("version"), "data": chosen}), encoding="utf-8")
    n_qa = sum(len(q["qas"]) for d in chosen for p in d["paragraphs"] for q in [p])
    print(f"Wrote {len(chosen)} contracts to {SAMPLES} and {SUBSET}")


if __name__ == "__main__":
    main()
