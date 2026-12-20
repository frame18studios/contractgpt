"""ContractGPT – privacy-first contract intelligence UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.generation.answer import ExtractiveAnswerer
from src.generation.generate import (
    generate_answer,
    load_contract_gpt,
    load_span_model,
    predict_span,
)
from src.ingestion.chunker import chunk_pages
from src.ingestion.loader import load_document
from src.retrieval.pipeline import RetrievalConfig, RetrievalPipeline

st.set_page_config(page_title="ContractGPT", page_icon="📜", layout="wide")

SAMPLE_DIR = Path("data/samples")


@st.cache_resource(show_spinner="Loading ContractGPT...")
def get_model():
    return load_contract_gpt()


@st.cache_resource(show_spinner="Loading span extractor...")
def get_span_model():
    return load_span_model()


def read_uploads(uploaded_files, use_samples: bool) -> list:
    pages = []
    for uploaded in uploaded_files or []:
        suffix = Path(uploaded.name).suffix or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name
        pages.extend(load_document(tmp_path))
    if use_samples and SAMPLE_DIR.exists():
        for doc in sorted(SAMPLE_DIR.iterdir()):
            if doc.suffix.lower() in {".pdf", ".txt"}:
                pages.extend(load_document(doc))
    return pages


st.title("📜 ContractGPT")
st.caption(
    "Ask questions about contracts – answered by a GPT we trained from scratch on CUAD. "
    "Fully offline, with source citations."
)

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload contracts", type=["pdf", "txt"], accept_multiple_files=True
    )
    use_samples = st.checkbox("Include sample contracts", value=not uploads)

    st.header("Retrieval (TF-IDF)")
    chunk_size = st.select_slider("Chunk size", options=[512, 1024, 2048], value=1024)
    ngram_max = st.slider("Max n-gram", 1, 3, 2)
    top_k = st.slider("Context chunks", 1, 8, 3)
    build = st.button("Build index", type="primary", use_container_width=True)

    st.header("Answer")
    mode = st.radio("Answer mode", ["ContractGPT", "Span extractor", "Extractive baseline"])

config = RetrievalConfig(ngram_max=ngram_max, top_k=top_k)

if build:
    pages = read_uploads(uploads, use_samples)
    if not pages:
        st.warning("Upload at least one contract or enable the sample contracts.")
    else:
        with st.spinner(f"Indexing {len(pages)} pages..."):
            chunks = chunk_pages(pages, chunk_size=chunk_size)
            pipeline = RetrievalPipeline(config)
            pipeline.build(chunks)
            st.session_state["pipeline"] = pipeline
            st.session_state["messages"] = []
        st.success(
            f"Indexed {len(chunks)} chunks from {len({p.document for p in pages})} documents."
        )

pipeline: RetrievalPipeline | None = st.session_state.get("pipeline")
if pipeline is None:
    st.info("Upload contracts (or use the samples) and press **Build index** to start.")
    st.stop()

try:
    model, tokenizer, device = get_model()
    model_error = None
except Exception as exc:  # noqa: BLE001 - show a friendly message in the UI
    model, tokenizer, device = None, None, "cpu"
    model_error = str(exc)

span_model = span_tokenizer = None
try:
    span_model, span_tokenizer, _ = get_span_model()
except Exception:  # noqa: BLE001 - span model is optional
    pass

if model_error and mode == "ContractGPT":
    st.warning(
        "ContractGPT checkpoint not found in `artifacts/`. "
        "Run `python train.py` first, or switch to the extractive baseline. "
        f"({model_error})"
    )
if span_model is None and mode == "Span extractor":
    st.warning("Span extractor checkpoint not found. Run `python train.py --stage span`.")

for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for cite in message.get("citations", []):
            with st.expander(f"📄 {cite['document']} (score {cite['score']:.2f})"):
                st.write(cite["snippet"])

if question := st.chat_input("e.g. What is the termination notice period?"):
    st.session_state.setdefault("messages", []).append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    retrieved = pipeline.search(question)
    context = "\n".join(c.text for c, _ in retrieved)[:2400]
    citations = [
        {"document": c.document, "snippet": c.text[:400], "score": s}
        for c, s in retrieved
    ]

    if mode == "ContractGPT" and model is not None:
        answer_text = generate_answer(model, tokenizer, question, context, device)
    elif mode == "Span extractor" and span_model is not None:
        answer_text = predict_span(
            span_model, span_tokenizer, question, context, next(span_model.parameters()).device.type
        )
    else:
        answer_text = ExtractiveAnswerer().answer(question, retrieved).text

    with st.chat_message("assistant"):
        st.markdown(answer_text or "No relevant passage found.")
        for cite in citations:
            with st.expander(f"📄 {cite['document']} (score {cite['score']:.2f})"):
                st.write(cite["snippet"])

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer_text, "citations": citations}
    )
