"""
Streamlit frontend for the RAG PDF Q&A system.

Three things happen here:
    - Upload a PDF and run the ingestion pipeline on it.
    - Ask questions in a chat-style interface.
    - Show the source chunks that backed each answer, so the user can
      verify the model didn't make anything up.

The RAGPipeline lives in st.session_state so we don't re-load the
embedding model (which takes a few seconds) on every rerun.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.ingestion import ScannedPDFError
from rag.pipeline import Answer, RAGPipeline


load_dotenv()

st.set_page_config(
    page_title="PDF Q&A",
    page_icon="📄",
    layout="centered",
)


# ---------- session state ----------

def _get_pipeline() -> RAGPipeline:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RAGPipeline()
    return st.session_state.pipeline


def _init_state() -> None:
    if "history" not in st.session_state:
        # Each entry: {"question": str, "answer": str, "sources": [SearchResult]}
        st.session_state.history = []
    if "current_pdf_name" not in st.session_state:
        st.session_state.current_pdf_name = None


def _reset_all() -> None:
    st.session_state.history = []
    st.session_state.current_pdf_name = None
    if "pipeline" in st.session_state:
        st.session_state.pipeline.reset()


# ---------- ingestion ----------

def _ingest_uploaded_file(uploaded) -> None:
    pipeline = _get_pipeline()

    # Streamlit gives us a BytesIO; the PDF readers want a real path.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)

    try:
        with st.spinner(f"Reading and indexing {uploaded.name}…"):
            report = pipeline.ingest(tmp_path)
    except ScannedPDFError as e:
        st.error(str(e))
        return
    except Exception as e:  # surface anything else clearly to the user
        st.error(f"Failed to ingest PDF: {e}")
        return
    finally:
        tmp_path.unlink(missing_ok=True)

    st.session_state.current_pdf_name = uploaded.name
    st.session_state.history = []

    if report.num_chunks <= 1:
        st.warning(
            "This PDF is very short — only one chunk was produced. "
            "Retrieval still works, but answers will be less specific "
            "than on a longer document."
        )
    st.success(
        f"Indexed **{uploaded.name}** — {report.num_pages} pages, "
        f"{report.num_chunks} chunks."
    )


# ---------- rendering ----------

def _render_answer(entry: dict) -> None:
    st.markdown(f"**You:** {entry['question']}")
    st.markdown(f"**Answer:** {entry['answer']}")

    sources = entry["sources"]
    if sources:
        with st.expander(f"Sources ({len(sources)} chunks used)"):
            for i, r in enumerate(sources, start=1):
                st.markdown(
                    f"**Source {i}** · page {r.chunk.page_number} · "
                    f"similarity {r.score:.2f}"
                )
                st.caption(r.chunk.text)
                st.divider()


# ---------- main ----------

def main() -> None:
    _init_state()

    st.title("PDF Q&A")
    st.caption(
        "Upload a PDF and ask questions about it. Answers come with the "
        "source chunks they were built from."
    )

    with st.sidebar:
        st.header("Document")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded is not None and uploaded.name != st.session_state.current_pdf_name:
            _ingest_uploaded_file(uploaded)

        if st.session_state.current_pdf_name:
            st.markdown(f"**Active:** {st.session_state.current_pdf_name}")

        if st.button("Reset / upload a new document"):
            _reset_all()
            st.rerun()

    pipeline = _get_pipeline()

    if not pipeline.is_ready:
        st.info("Upload a PDF in the sidebar to get started.")
        return

    # Replay chat history
    for entry in st.session_state.history:
        _render_answer(entry)
        st.divider()

    question = st.chat_input("Ask a question about the document")
    if question:
        with st.spinner("Thinking…"):
            answer: Answer = pipeline.ask(question)
        st.session_state.history.append(
            {
                "question": question,
                "answer": answer.text,
                "sources": answer.sources,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
