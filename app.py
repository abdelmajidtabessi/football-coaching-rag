"""Streamlit interface.  Usage:  streamlit run app.py"""
import streamlit as st

import config
from rag import RAGPipeline

st.set_page_config(page_title="Football Coaching Assistant", page_icon="⚽", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model and vector index...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def render_assistant(entry: dict, diagnostic: bool) -> None:
    st.markdown(entry["answer"])
    if entry["sources"]:
        st.caption(
            "Sources: " + " · ".join(f"{s['title']}, p. {s['page']}" for s in entry["sources"])
        )
    if diagnostic:
        with st.expander(f"Retrieved chunks ({len(entry['retrieved'])})"):
            for i, chunk in enumerate(entry["retrieved"], start=1):
                status = "used" if chunk["used"] else "below threshold"
                st.markdown(
                    f"**[{i}] {chunk['title']}, page {chunk['page']}** "
                    f"· similarity {chunk['score']:.3f} · {status}"
                )
                st.text(chunk["text"])


try:
    pipeline = load_pipeline()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks retrieved (Top-k)", 1, 10, config.TOP_K)
    threshold = st.slider(
        "Minimum similarity", 0.0, 1.0, float(config.SIMILARITY_THRESHOLD), 0.01,
        help="Chunks below this cosine similarity are ignored. If none passes, "
             "the assistant reports that the corpus is insufficient.",
    )
    diagnostic = st.toggle("Diagnostic mode (show retrieved chunks)", value=False)
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()

    st.divider()
    llm_name = config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.OLLAMA_MODEL
    st.caption(f"LLM: {config.LLM_PROVIDER} / {llm_name}")
    st.caption(f"Embeddings: {config.EMBEDDING_MODEL}")
    st.markdown("**Corpus**")
    for info in config.DOCUMENTS.values():
        st.markdown(f"- [{info['title']}]({info['url']})")

st.title("⚽ Football Coaching Assistant")
st.caption("Ask a question about coaching. Answers come only from the indexed documents.")

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        render_assistant(entry, diagnostic)

if question := st.chat_input("Ask a question (English or French)..."):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents and generating an answer..."):
                result = pipeline.ask(question, k=top_k, threshold=threshold)
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()
        entry = {"question": question, **result}
        render_assistant(entry, diagnostic)
    st.session_state.history.append(entry)
