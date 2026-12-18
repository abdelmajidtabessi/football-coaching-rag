"""Query pipeline: retrieval -> context augmentation -> answer generation."""
import re

import chromadb
import requests
from sentence_transformers import SentenceTransformer

import config

INSUFFICIENT_MESSAGE = (
    "Insufficient information in the corpus to answer this question. / "
    "Information insuffisante dans le corpus pour répondre à cette question."
)

SYSTEM_PROMPT = (
    "You are an assistant for football (soccer) coaches. Answer the question using ONLY "
    "the numbered context passages provided by the user.\n"
    "Rules:\n"
    "1. Do not use outside knowledge and do not guess.\n"
    "2. If the passages do not contain enough information to answer, say so clearly in one "
    "or two sentences and do not invent an answer.\n"
    "3. Cite the passages you used with their numbers, like [1] or [2][3].\n"
    "4. Answer in the same language as the question (the passages are in English).\n"
    "5. Be concise and practical."
)


# 7. Context augmentation -------------------------------------------------------
def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] (source: {c['title']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    user_prompt = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


# 8. Answer generation ----------------------------------------------------------
def _generate_groq(messages: list[dict]) -> str:
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or set LLM_PROVIDER=ollama to use a local model."
        )
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=messages,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


def _generate_ollama(messages: list[dict]) -> str:
    try:
        response = requests.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": config.LLM_TEMPERATURE},
            },
            timeout=300,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {config.OLLAMA_URL} (model {config.OLLAMA_MODEL}): {exc}"
        ) from exc
    return response.json()["message"]["content"].strip()


def generate(messages: list[dict]) -> str:
    if config.LLM_PROVIDER == "groq":
        return _generate_groq(messages)
    if config.LLM_PROVIDER == "ollama":
        return _generate_ollama(messages)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{config.LLM_PROVIDER}' (use 'groq' or 'ollama').")


class RAGPipeline:
    def __init__(self) -> None:
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        try:
            self.collection = client.get_collection(config.COLLECTION_NAME)
        except Exception as exc:
            raise RuntimeError(
                "Vector index not found. Run `python download_corpus.py` then `python ingest.py`."
            ) from exc
        if self.collection.count() == 0:
            raise RuntimeError("The vector index is empty. Run `python ingest.py`.")

    # 6. Retrieval ---------------------------------------------------------------
    def retrieve(self, question: str, k: int) -> list[dict]:
        query_embedding = self.embedder.encode(
            [config.QUERY_PREFIX + question], normalize_embeddings=True
        ).tolist()
        result = self.collection.query(query_embeddings=query_embedding, n_results=k)

        chunks = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            chunks.append(
                {
                    "text": text,
                    "source": meta["source"],
                    "title": config.title_for(meta["source"]),
                    "page": meta["page"],
                    "score": 1.0 - distance,  # cosine similarity
                }
            )
        return chunks

    def ask(self, question: str, k: int = config.TOP_K,
            threshold: float = config.SIMILARITY_THRESHOLD) -> dict:
        retrieved = self.retrieve(question, k)
        for chunk in retrieved:
            chunk["used"] = chunk["score"] >= threshold
        used = [c for c in retrieved if c["used"]]

        # Not enough relevant context: do not call the LLM at all.
        if not used:
            return {
                "answer": INSUFFICIENT_MESSAGE,
                "sources": [],
                "retrieved": retrieved,
                "sufficient": False,
            }

        answer = generate(build_messages(question, used))

        # Keep the sources the model actually cited; fall back to all used chunks.
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        cited_chunks = [c for i, c in enumerate(used, start=1) if i in cited] or used
        sources, seen = [], set()
        for c in cited_chunks:
            key = (c["title"], c["page"])
            if key not in seen:
                seen.add(key)
                sources.append({"title": c["title"], "page": c["page"]})

        return {"answer": answer, "sources": sources, "retrieved": retrieved, "sufficient": True}
