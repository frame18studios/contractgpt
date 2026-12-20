from src.evaluation.qa_metrics import exact_match, token_f1
from src.evaluation.metrics import mrr, recall_at_k
from src.ingestion.chunker import chunk_pages
from src.ingestion.loader import Page


def test_chunks_stay_on_their_page():
    pages = [
        Page(document="a.txt", page_number=1, text="Short first page. " * 80),
        Page(document="a.txt", page_number=2, text="Second page content. " * 80),
    ]
    chunks = chunk_pages(pages, chunk_size=200, overlap=20)
    assert {c.page_number for c in chunks} == {1, 2}
    for chunk in chunks:
        source = pages[chunk.page_number - 1].text
        assert chunk.text[:30] in source


def test_exact_match_and_f1():
    assert exact_match("New York", "new york") == 1.0
    assert exact_match("York", "New York") == 0.0
    assert token_f1("New York", "New York") == 1.0
    assert 0.0 < token_f1("New York City", "New York") < 1.0


def test_retrieval_metrics():
    rankings = [["a", "b"], ["c", "d"]]
    golds = [["b"], ["c"]]
    assert recall_at_k(rankings, golds, k=2) == 1.0
    assert recall_at_k(rankings, golds, k=1) == 0.5
    assert mrr(rankings, golds) == (1 / 2 + 1) / 2


def test_qa_labels_predict_the_next_token():
    from src.data.cuad import QAExample
    from src.data.dataset import QADataset
    from src.tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer.train(
        ["the seller shall deliver the goods. " * 10], vocab_size=300
    )
    example = QAExample(
        contract="c",
        question="Who delivers the goods?",
        answer="the seller",
        answer_start=0,
        context="the seller shall deliver the goods. " * 10,
    )
    sample = QADataset(tokenizer, [example], block_size=128)[0]
    ids = sample.input_ids.tolist()
    labels = sample.labels.tolist()
    assert any(label != -100 for label in labels)
    for i, label in enumerate(labels):
        if label != -100:
            assert label == ids[i + 1], "label must be the next input token"
