from src.tokenizer.bpe import BPETokenizer


def test_roundtrip():
    texts = ["the agreement shall terminate upon notice. " * 20, "GOVERNING LAW. New York."]
    tokenizer = BPETokenizer.train(texts, vocab_size=400, min_frequency=2)
    for text in texts:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_compression():
    text = "the parties agree that the agreement may be terminated " * 50
    tokenizer = BPETokenizer.train([text], vocab_size=300, min_frequency=2)
    ids = tokenizer.encode(text)
    assert len(ids) < len(text)


def test_save_load(tmp_path):
    tokenizer = BPETokenizer.train(["indemnification obligations survive. " * 10], vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    text = "indemnification obligations"
    assert loaded.encode(text) == tokenizer.encode(text)
