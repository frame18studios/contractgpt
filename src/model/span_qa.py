"""Span-extraction QA head on top of our from-scratch GPT backbone.

Instead of generating the answer token by token, the model predicts the start
and end token positions of the answer inside the retrieved context.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

from .gpt import GPT


class SpanQAModel(nn.Module):
    def __init__(self, backbone: GPT):
        super().__init__()
        self.backbone = backbone
        self.span_head = nn.Linear(backbone.config.n_embd, 2)
        nn.init.normal_(self.span_head.weight, std=0.02)
        nn.init.zeros_(self.span_head.bias)

    def forward(
        self,
        idx: torch.Tensor,
        start: torch.Tensor | None = None,
        end: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        hidden = self.backbone.hidden(idx)
        logits = self.span_head(hidden)  # (B, T, 2)
        start_logits, end_logits = logits[..., 0], logits[..., 1]
        loss = None
        if start is not None and end is not None:
            loss = F.cross_entropy(start_logits, start) + F.cross_entropy(end_logits, end)
        return (start_logits, end_logits), loss
