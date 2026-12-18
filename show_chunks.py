"""Print some chunks to inspect them.

Examples:
  python show_chunks.py                       # 5 random chunks from the Chroma index
  python show_chunks.py -n 10                 # 10 chunks
  python show_chunks.py --source special      # only files whose name contains "special"
  python show_chunks.py --page 12             # only chunks from page 12
  python show_chunks.py --raw                 # chunk the PDFs on the fly (no index needed)
"""
import argparse
import random
import sys

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # avoid Windows console errors


def chunks_from_index() -> list[dict]:
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        collection = client.get_collection(config.COLLECTION_NAME)
    except Exception:
        sys.exit("No index found. Run `python ingest.py` first, or use --raw.")
    data = collection.get(include=["documents", "metadatas"])
    return [
        {"text": text, "metadata": meta}
        for text, meta in zip(data["documents"], data["metadatas"])
    ]


def chunks_from_pdfs() -> list[dict]:
    import ingest

    chunks = []
    for pdf in sorted(config.DATA_DIR.glob("*.pdf")):
        chunks.extend(ingest.chunk_pages(ingest.load_pages(pdf)))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Print some chunks.")
    parser.add_argument("-n", type=int, default=5, help="number of chunks to print")
    parser.add_argument("--source", default="", help="keep files whose name contains this text")
    parser.add_argument("--page", type=int, default=None, help="keep only this page number")
    parser.add_argument("--raw", action="store_true", help="chunk the PDFs instead of reading the index")
    parser.add_argument("--first", action="store_true", help="take the first chunks instead of random ones")
    args = parser.parse_args()

    chunks = chunks_from_pdfs() if args.raw else chunks_from_index()
    total = len(chunks)

    if args.source:
        chunks = [c for c in chunks if args.source.lower() in c["metadata"]["source"].lower()]
    if args.page is not None:
        chunks = [c for c in chunks if c["metadata"]["page"] == args.page]
    if not chunks:
        sys.exit("No chunk matches these filters.")

    if args.first:
        chunks.sort(key=lambda c: (c["metadata"]["source"], c["metadata"]["page"], c["metadata"]["chunk_index"]))
        chosen = chunks[: args.n]
    else:
        chosen = random.sample(chunks, min(args.n, len(chunks)))

    print(f"{len(chunks)} matching chunks (out of {total}). Showing {len(chosen)}.\n")
    for i, chunk in enumerate(chosen, start=1):
        meta = chunk["metadata"]
        title = config.title_for(meta["source"])
        print("=" * 80)
        print(f"[{i}] {title} | page {meta['page']} | chunk {meta['chunk_index']} | {len(chunk['text'])} chars")
        print("-" * 80)
        print(chunk["text"])
    print("=" * 80)


if __name__ == "__main__":
    main()
