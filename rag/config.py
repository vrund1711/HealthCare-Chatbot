"""RAG settings for the static WHO corpus (not a user-upload index)."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "corpus" / "who"
INDEX_DIR = ROOT_DIR / "data" / "faiss"

# PubMedBERT fine-tuned for semantic search (Sentence-Transformers).
# Raw BioBERT/PubMedBERT MLM checkpoints are a poor retrieval default
# because they were not contrastively trained as sentence encoders.
EMBEDDING_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
EMBEDDING_MODEL_FALLBACK = "NeuML/pubmedbert-base-embeddings"

# Structure-aware chunking targets from the project spec.
CHUNK_MIN_TOKENS = 300
CHUNK_MAX_TOKENS = 500
CHUNK_OVERLAP_RATIO = 0.12  # 10–15% overlap

# Single-stage exact search. No rerank: corpus is small and focused.
TOP_K = 5
MIN_COSINE_SCORE = 0.22

FAISS_INDEX_PATH = INDEX_DIR / "who.flat.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

SKIP_CORPUS_FILES = {"SOURCES.md", "README.md"}

# Groq retired llama-3.3-70b-versatile on 16 Aug 2026 (free/developer tier).
GROQ_CHAT_MODEL = "openai/gpt-oss-120b"
GROQ_CHAT_MODEL_FALLBACKS = (
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-20b",
)
