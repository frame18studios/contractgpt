# Build Log / Report Notes

Running log for the project report. Add entries daily: what was done, decisions,
metrics, screenshots.

## Day 1 – environment & skeleton
- Python 3.11 venv created (system default 3.14 is too new for ML wheels)
- PyTorch 2.11 + CUDA 12.8 installed; RTX 5070 Ti Laptop (12 GB) verified working
- Repo skeleton created

## Build log
- BPE tokenizer trained on 510 CUAD contracts: vocab 8,192, 2.66 chars/token.
- GPT (6.95M params) pretrained 2,000 steps on 9.58M tokens: eval loss 3.76 → 2.78.
- Test suite: 9 tests passing (tokenizer roundtrip, chunking, metrics, model causality).
- QA fine-tuning started on train_separate_questions.json.

## Scope decisions
- No pretrained models: our own BPE tokenizer + decoder-only GPT, trained on CUAD.
- Context selection uses TF-IDF (lexical, local); the GPT generates the answer.
- Extractive TF-IDF baseline kept for comparison in the report.
- Everything runs locally – no API, no LLM server.
