# ContractGPT

**A generative contract-question-answering model built and trained entirely from scratch – our own tokenizer, our own transformer, our own weights. Privacy-first: everything runs locally.**

> Internship final project · CUAD dataset · PyTorch · Streamlit

## Why

Legal teams cannot upload client contracts to cloud AI tools. ContractGPT runs
on-device and is trained by us on the expert-labeled CUAD dataset – no
pretrained model, no API, no data leaving the machine.

## What we built (all from scratch)

| Component | File |
|---|---|
| Byte-level BPE tokenizer (trained on CUAD) | `src/tokenizer/bpe.py` |
| Decoder-only transformer (attention, LayerNorm, MLP, weight tying) | `src/model/gpt.py` |
| CUAD parsing + QA formatting with masked loss | `src/data/cuad.py`, `src/data/dataset.py` |
| Pretraining + fine-tuning loops, cosine LR, AdamW groups | `src/training/trainer.py` |
| TF-IDF context retrieval | `src/retrieval/tfidf.py` |
| Extractive baseline (for comparison) | `src/generation/answer.py` |
| Evaluation (EM / F1 / retrieval metrics) | `src/evaluation/` |
| Streamlit UI | `app.py` |

## How it works

```
CUAD contracts ─► our BPE tokenizer ─► our GPT (pretrained on contract text)
                                             │
Question ─► TF-IDF retrieval of clauses ─► "Q: ... C: ... A:" ─► generated answer
                                             │
                                      Streamlit UI (citations)
```

## Results (100 test questions)

| System | EM | F1 |
|---|---|---|
| ContractGPT (17.5M params) | 0.00 | 0.180 |
| Span extractor | 0.03 | 0.085 |
| Extractive TF-IDF baseline | 0.00 | 0.285 |

Retrieval recall@3: 0.47. Full analysis in `report/report.pdf`.

## Quickstart

```bash
# Windows: double-click run.bat, or:
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained checkpoint is included in `artifacts/`, so the app runs immediately.

## Training from scratch

```bash
python train.py --stage all            # tokenizer -> pretrain -> fine-tune
python train.py --stage finetune       # fine-tune only
```

## Evaluation

```bash
python evaluate.py                    # EM / F1 on the CUAD test split
```

## Dataset

[CUAD](https://www.atticusprojectai.org/cuad) – 510 public contracts with
~13k expert-labeled question/answer pairs (CC-BY-4.0). A sample lives in
`data/`; the full set is fetched by `data/fetch_data.py`.

## Project structure

```
├── app.py                  # Streamlit UI (entrypoint)
├── train.py                # tokenizer + pretraining + fine-tuning
├── evaluate.py             # metrics on the CUAD test split
├── artifacts/              # tokenizer + trained checkpoint
├── src/
│   ├── tokenizer/          # from-scratch BPE
│   ├── model/              # from-scratch GPT
│   ├── data/               # CUAD loading, datasets, batching
│   ├── training/           # optimizer, schedule, train loops
│   ├── retrieval/          # TF-IDF retrieval
│   ├── generation/         # sampling + extractive baseline
│   └── evaluation/         # EM/F1 and retrieval metrics
├── data/                   # dataset samples
├── notebooks/              # experiments and charts
└── report/                 # final report PDF
```
