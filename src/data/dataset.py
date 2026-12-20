"""Datasets: language-modeling windows and masked QA fine-tuning examples."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from ..tokenizer.bpe import BPETokenizer
from .cuad import QAExample, window_context


@dataclass
class QASample:
    input_ids: torch.Tensor
    labels: torch.Tensor


class TokenizedCorpus:
    """One long token stream, sampled into random LM windows."""

    def __init__(self, tokenizer: BPETokenizer, texts: list[str]):
        ids: list[int] = []
        for text in texts:
            ids.extend(tokenizer.encode(text, add_eos=True))
        self.data = torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, block_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(len(self.data) - block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([self.data[i : i + block_size] for i in ix])
        y = torch.stack([self.data[i + 1 : i + 1 + block_size] for i in ix])
        return x, y


class QADataset(Dataset):
    """'Q: ... C: ... A: answer' with loss only on the answer tokens."""

    def __init__(
        self,
        tokenizer: BPETokenizer,
        examples: list[QAExample],
        block_size: int = 512,
    ):
        self.samples: list[QASample] = []
        for ex in examples:
            context = window_context(ex.context, ex.answer_start, ex.answer)
            prompt = f"Q: {ex.question}\nC: {context}\nA:"
            prompt_ids = tokenizer.encode(prompt)
            answer_ids = tokenizer.encode(" " + ex.answer, add_eos=True)
            budget = block_size - len(answer_ids)
            if budget < 16:
                continue
            prompt_ids = prompt_ids[-budget:]  # keep the text closest to the answer
            ids = prompt_ids + answer_ids
            # Next-token targets: the last prompt token predicts the first answer
            # token, so labels are shifted one position left of the inputs.
            labels = [-100] * (len(prompt_ids) - 1) + answer_ids + [-100]
            self.samples.append(
                QASample(
                    input_ids=torch.tensor(ids, dtype=torch.long),
                    labels=torch.tensor(labels, dtype=torch.long),
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> QASample:
        return self.samples[i]


def collate(samples: list[QASample], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a batch; padding is ignored by the loss."""
    max_len = max(len(s.input_ids) for s in samples)
    input_ids = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(samples), max_len), -100, dtype=torch.long)
    for i, s in enumerate(samples):
        n = len(s.input_ids)
        input_ids[i, :n] = s.input_ids
        labels[i, :n] = s.labels
    return input_ids, labels


@dataclass
class SpanSample:
    input_ids: torch.Tensor
    start: int
    end: int


class SpanQADataset(Dataset):
    """Locates the annotated answer span inside the tokenized context."""

    def __init__(
        self,
        tokenizer: BPETokenizer,
        examples: list[QAExample],
        block_size: int = 512,
        context_chars: int = 900,
    ):
        self.samples: list[SpanSample] = []
        half = context_chars // 2
        for ex in examples:
            window_start = max(0, ex.answer_start - half)
            context = ex.context[window_start : window_start + context_chars]
            local_start = ex.answer_start - window_start
            local_end = local_start + len(ex.answer)
            if local_start < 0 or local_end > len(context):
                continue

            prefix = f"Q: {ex.question}\nC: "
            ids, offsets = tokenizer.encode_with_offsets(prefix + context + "\nA:")
            if len(ids) > block_size:
                continue
            answer_start = len(prefix) + local_start
            answer_end = len(prefix) + local_end

            start_tok = next(
                (i for i, (s, e) in enumerate(offsets) if e > answer_start and s < answer_end),
                None,
            )
            end_tok = next(
                (
                    i
                    for i in range(len(offsets) - 1, -1, -1)
                    if offsets[i][0] < answer_end and offsets[i][1] > answer_start
                ),
                None,
            )
            if start_tok is None or end_tok is None or end_tok < start_tok:
                continue
            self.samples.append(
                SpanSample(input_ids=torch.tensor(ids, dtype=torch.long), start=start_tok, end=end_tok)
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> SpanSample:
        return self.samples[i]


def collate_span(
    samples: list[SpanSample], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(s.input_ids) for s in samples)
    input_ids = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(samples):
        input_ids[i, : len(s.input_ids)] = s.input_ids
    start = torch.tensor([s.start for s in samples], dtype=torch.long)
    end = torch.tensor([s.end for s in samples], dtype=torch.long)
    return input_ids, start, end
