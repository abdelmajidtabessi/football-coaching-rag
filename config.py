"""Central configuration for the football coaching RAG assistant."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "football_coaching"

# Corpus: file name -> title and public download link.
# Any other PDF dropped in data/ is indexed too (its title falls back to the file name).
DOCUMENTS = {
    "fa_new_coaches_starter_pack.pdf": {
        "title": "The FA Coaching Manual - New coaches starter pack",
        "url": "https://www.thefa.com/-/media/cfa/wiltshirefa/files/coaches/inspire/tcm-new-coaches-starter-pack-final-compressed.ashx",
    },
    "giz_football_builds_generations.pdf": {
        "title": "GIZ - Football Builds Generations",
        "url": "https://www.Sport-for-development.com/imglib/downloads/Manuale/giz2019-en-manual-football-builds-generations.pdf",
    },
    "special_olympics_football_coaching_guide_2021.pdf": {
        "title": "Special Olympics - Football Coaching Guide 2021",
        "url": "https://media.specialolympics.org/resources/sports-essentials/coaching-guides/Sports-Essentials-Football-Coaching-Guide-2021.pdf",
    },
}

# Embeddings. multilingual-e5 models expect "query: " / "passage: " prefixes;
# remove them if you switch to a model family that does not use them.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Chunking (characters)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_PAGE_CHARS = 40  # pages with less text (covers, blank pages) are skipped

# Retrieval
TOP_K = 5
# Cosine similarity below which a chunk is ignored. Tune it with the diagnostic mode.
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.78"))

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()  # "groq" or "ollama"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 700


def title_for(source: str) -> str:
    """Human-readable title of a corpus file."""
    return DOCUMENTS.get(source, {}).get("title", source)
