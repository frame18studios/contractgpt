import torch

from src.model.gpt import GPT, GPTConfig


def tiny_model() -> GPT:
    return GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0))


def test_forward_shapes():
    model = tiny_model()
    x = torch.randint(0, 64, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, 64)
    assert loss is not None and loss.item() > 0


def test_causal_masking():
    model = tiny_model().eval()
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        logits_full, _ = model(x, x)  # full logits for every position
        logits_short, _ = model(x[:, :4])
    # Position 3's prediction must not change when later tokens are added.
    assert torch.allclose(logits_full[0, 3], logits_short[0, -1], atol=1e-5)


def test_generate():
    model = tiny_model().eval()
    x = torch.tensor([[1, 2, 3]])
    out = model.generate(x, max_new_tokens=5, temperature=1.0, top_k=10)
    assert out.shape == (1, 8)
