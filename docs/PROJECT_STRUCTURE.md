# Project structure

The repository is organized around a small, modular RAG pipeline:

- `app.py` — Streamlit user interface.
- `config.py` — application and model configuration.
- `download_corpus.py` — source-corpus download utility.
- `ingest.py` — document ingestion and vector-index preparation.
- `rag.py` — retrieval and answer-generation logic.
- `show_chunks.py` — inspection utility for chunked documents.
- `requirements.txt` — Python dependencies.
- `.env.example` — example environment-variable template; do not commit real secrets.
- `README.md` — setup and usage documentation.

## Suggested workflow

1. Configure provider credentials in a local environment file.
2. Download the corpus and run ingestion.
3. Inspect chunks and verify the vector index.
4. Start the Streamlit app and check that answers cite source documents/pages.

No application code, corpus data, or credentials were changed.
