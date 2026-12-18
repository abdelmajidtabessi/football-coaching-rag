"""Indexing pipeline: loading -> parsing -> chunking -> embeddings -> Chroma.

Usage:  python ingest.py
"""
import re
import sys
from pathlib import Path

import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


# 1-2. Loading, parsing & preprocessing -------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")                # soft hyphens
    text = re.sub(r"Page \| \d+\s+Football Coaching Guide 2021", " ", text)  # repeated footer (Special Olympics)
    text = re.sub(r"[\uE000-\uF8FF]", "- ", text)    # private-use bullet glyphs -> "- "
    text = re.sub(r"-\n(?=[a-z])", "", text)         # re-join words hyphenated at line end
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)     # single line breaks -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pages(pdf_path: Path) -> list[dict]:
    """Return one dict per page that contains extractable text."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if len(text) >= config.MIN_PAGE_CHARS:
                pages.append({"source": pdf_path.name, "page": number, "text": text})
    return pages


# 3. Chunking & metadata ------------------------------------------------------
def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split page by page so every chunk keeps an exact page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = []
    for page in pages:
        for index, piece in enumerate(splitter.split_text(page["text"])):
            chunks.append(
                {
                    "id": f"{page['source']}::p{page['page']}::c{index}",
                    "text": piece,
                    "metadata": {
                        "source": page["source"],
                        "page": page["page"],
                        "chunk_index": index,
                    },
                }
            )
    return chunks


# 4-5. Embeddings, indexing & storage ----------------------------------------
def build_index() -> None:
    import chromadb
    from sentence_transformers import SentenceTransformer

    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit("No PDF found in data/. Run `python download_corpus.py` first.")

    chunks = []
    for pdf in pdfs:
        pages = load_pages(pdf)
        doc_chunks = chunk_pages(pages)
        print(f"{pdf.name}: {len(pages)} pages with text, {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)

    if not chunks:
        sys.exit("No extractable text found (scanned PDFs need OCR, which is not supported).")

    print(f"Embedding {len(chunks)} chunks with {config.EMBEDDING_MODEL} ...")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    embeddings = model.encode(
        [config.PASSAGE_PREFIX + c["text"] for c in chunks],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(config.COLLECTION_NAME)  # rebuild from scratch
    except Exception:
        pass
    collection = client.create_collection(
        config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    batch_size = 500
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings[start : start + batch_size].tolist(),
            metadatas=[c["metadata"] for c in batch],
        )

    print(f"Done: {collection.count()} chunks stored in {config.CHROMA_DIR}")


if __name__ == "__main__":
    build_index()
