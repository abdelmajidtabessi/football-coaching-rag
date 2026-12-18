<!-- Portfolio summary -->

# Football Coaching Assistant — Retrieval-Augmented Generation

> A source-grounded question-answering application that retrieves relevant passages from coaching manuals and returns answers with document and page references.

**Focus:** Generative AI · RAG · LangChain · multilingual-e5 embeddings · Chroma · Groq/Ollama · Streamlit

The pipeline covers document ingestion, chunking, vector indexing, retrieval, context assembly, and grounded answer generation. Existing setup instructions and design details are retained below.

---

# Football Coaching Assistant (RAG)

A question-answering app that answers **only** from three public coaching manuals and shows its sources (document + page).
Pipeline: PyMuPDF -> LangChain text splitter -> multilingual-e5 embeddings -> Chroma -> Groq / Ollama LLM -> Streamlit UI.

## Corpus
| File | Document |
|---|---|
| `fa_new_coaches_starter_pack.pdf` | [The FA Coaching Manual - New coaches starter pack](https://www.thefa.com/-/media/cfa/wiltshirefa/files/coaches/inspire/tcm-new-coaches-starter-pack-final-compressed.ashx) |
| `giz_football_builds_generations.pdf` | [GIZ - Football Builds Generations](https://www.Sport-for-development.com/imglib/downloads/Manuale/giz2019-en-manual-football-builds-generations.pdf) |
| `special_olympics_football_coaching_guide_2021.pdf` | [Special Olympics - Football Coaching Guide 2021](https://media.specialolympics.org/resources/sports-essentials/coaching-guides/Sports-Essentials-Football-Coaching-Guide-2021.pdf) |

The PDFs are copyrighted by their publishers and are **not** stored in this repository: `download_corpus.py` fetches them.
You can add more text-based PDFs to `data/` and re-run `ingest.py`.

Page numbers in the answers are PDF page indexes (the first page of the file is page 1), which can differ from the numbers printed on the pages, e.g. in the Special Olympics guide.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python download_corpus.py          # downloads the PDFs into data/
python ingest.py                   # parse, chunk, embed, index (first run downloads the embedding model)

cp .env.example .env               # then edit .env
streamlit run app.py
```

### LLM choice
- **Groq** (default): create a free key at https://console.groq.com and put it in `.env` as `GROQ_API_KEY`.
- **Ollama** (local, no key): install Ollama, run `ollama pull llama3.1:8b`, then set `LLM_PROVIDER=ollama` in `.env`.

## How it maps to the 8 RAG steps
| Step | Where |
|---|---|
| 1. Loading | `ingest.py` -> `load_pages` |
| 2. Parsing & preprocessing | `ingest.py` -> `clean_text` |
| 3. Chunking & metadata | `ingest.py` -> `chunk_pages` (source, page, chunk index) |
| 4. Embeddings | `ingest.py` -> `build_index` (`intfloat/multilingual-e5-small`) |
| 5. Indexing & storage | `ingest.py` -> Chroma (persistent, cosine) in `chroma_db/` |
| 6. Retrieval | `rag.py` -> `RAGPipeline.retrieve` (Top-k) |
| 7. Context augmentation | `rag.py` -> `build_messages` |
| 8. Answer generation | `rag.py` -> `generate` (Groq or Ollama) with cited sources |

## Features
- Answer with sources (document and page).
- **Diagnostic mode** (sidebar): shows every retrieved chunk with its similarity score.
- **Insufficient-information handling**: if no chunk reaches the similarity threshold, the LLM is not called and the app says the corpus is insufficient; the prompt also forbids answering beyond the context.
- Session history (cleared with the sidebar button). History is displayed but not sent to the LLM, so each question should be self-contained.

## Tuning the threshold
Similarity scores depend on the embedding model. Ask a few in-corpus questions and a few out-of-corpus ones with diagnostic mode on, compare the scores, and set the sidebar slider (or `SIMILARITY_THRESHOLD` in `.env`) between the two groups.

## Test questions
- What is the Play-Practice-Play model?
- How should I run my first session with young players? (Comment organiser ma première séance ?)
- What equipment do I need for a training session?
- What is the "Change It" tree model for adapting activities? / Comment adapter une activité pour des joueurs ayant une déficience intellectuelle ?
- How long should a warm-up last before training?
- Out of corpus (should be refused): Who is the manager of Real Madrid?
