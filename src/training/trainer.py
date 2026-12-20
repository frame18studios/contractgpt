"""Training utilities: optimizer, schedules and loops for LM + QA stages."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.dataset import QADataset, TokenizedCorpus, collate
from ..model.gpt import GPT, GPTConfig
from ..tokenizer.bpe import BPETokenizer


@dataclass
class TrainConfig:
    batch_size: int = 24
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 2000
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_batches: int = 20
    log_interval: int = 20
    epochs: int = 3
    seed: int = 42
    device: str = field(default_factory=lambda: get_device())


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def configure_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW with weight decay only on matrices (not on norms/embeddings/bias)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and name != "transformer.wpe.weight":
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def cosine_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    ratio = min(1.0, ratio)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * ratio))


@torch.no_grad()
def estimate_lm_loss(
    model: GPT, corpus: TokenizedCorpus, cfg: TrainConfig, block_size: int
) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = corpus.get_batch(cfg.batch_size, block_size)
        x, y = x.to(cfg.device), y.to(cfg.device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def pretrain(
    model: GPT, corpus: TokenizedCorpus, cfg: TrainConfig, block_size: int
) -> list[float]:
    """Language-model pretraining on contract text."""
    model.to(cfg.device).train()
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay)
    history: list[float] = []
    start = time.time()
    for step in range(cfg.max_steps):
        lr = cosine_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for _ in range(cfg.grad_accum):
            x, y = corpus.get_batch(cfg.batch_size, block_size)
            x, y = x.to(cfg.device), y.to(cfg.device)
            _, loss = model(x, y)
            (loss / cfg.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % cfg.log_interval == 0:
            history.append(loss.item())
            print(
                f"[pretrain] step {step:5d} | loss {loss.item():.4f} | lr {lr:.2e} "
                f"| {time.time() - start:6.1f}s",
                flush=True,
            )
        if step > 0 and step % cfg.eval_interval == 0:
            val = estimate_lm_loss(model, corpus, cfg, block_size)
            print(f"[pretrain] step {step:5d} | eval loss {val:.4f}", flush=True)
    return history


def finetune(
    model: GPT,
    dataset: QADataset,
    tokenizer: BPETokenizer,
    cfg: TrainConfig,
) -> list[float]:
    """Supervised QA fine-tuning; loss only on answer tokens."""
    model.to(cfg.device).train()
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_id),
        drop_last=True,
    )
    total_steps = (len(loader) * cfg.epochs) // cfg.grad_accum
    cfg.max_steps = total_steps
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay)
    history: list[float] = []
    step = 0
    micro = 0
    start = time.time()
    for epoch in range(cfg.epochs):
        for x, y in loader:
            lr = cosine_lr(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = x.to(cfg.device), y.to(cfg.device)
            _, loss = model(x, y)
            (loss / cfg.grad_accum).backward()
            micro += 1
            if micro % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                history.append(loss.item())
                if step % cfg.log_interval == 0:
                    print(
                        f"[finetune] epoch {epoch} step {step:5d} | loss {loss.item():.4f} "
                        f"| lr {lr:.2e} | {time.time() - start:6.1f}s",
                        flush=True,
                    )
                step += 1
    return history


def train_span_qa(
    model: nn.Module,
    dataset,
    tokenizer: BPETokenizer,
    cfg: TrainConfig,
) -> list[float]:
    """Supervised span-extraction training (start/end cross-entropy)."""
    from ..data.dataset import collate_span

    model.to(cfg.device).train()
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_span(batch, tokenizer.pad_id),
        drop_last=True,
    )
    cfg.max_steps = (len(loader) * cfg.epochs) // cfg.grad_accum
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay)
    history: list[float] = []
    step = 0
    micro = 0
    start_time = time.time()
    for epoch in range(cfg.epochs):
        for x, start, end in loader:
            lr = cosine_lr(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, start, end = x.to(cfg.device), start.to(cfg.device), end.to(cfg.device)
            _, loss = model(x, start, end)
            (loss / cfg.grad_accum).backward()
            micro += 1
            if micro % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                history.append(loss.item())
                if step % cfg.log_interval == 0:
                    print(
                        f"[span] epoch {epoch} step {step:5d} | loss {loss.item():.4f} "
                        f"| lr {lr:.2e} | {time.time() - start_time:6.1f}s",
                        flush=True,
                    )
                step += 1
    return history


def save_checkpoint(
    model: GPT, tokenizer: BPETokenizer, directory: str | Path, name: str = "model.pt"
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    torch.save({"model_state": model.state_dict(), "config": model.config.__dict__}, path)
    tokenizer.save(directory / "tokenizer.json")
    return path


def save_span_checkpoint(
    model: nn.Module, tokenizer: BPETokenizer, directory: str | Path, name: str = "span_model.pt"
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    torch.save(
        {"model_state": model.state_dict(), "config": model.backbone.config.__dict__}, path
    )
    tokenizer.save(directory / "tokenizer.json")
    return path


def load_checkpoint(path: str | Path) -> tuple[GPT, GPTConfig]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = GPTConfig(**payload["config"])
    model = GPT(config)
    model.load_state_dict(payload["model_state"])
    return model, config
