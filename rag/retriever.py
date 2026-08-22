"""Single-stage exact similarity search over the static WHO FAISS index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from rag.config import CHUNKS_PATH, FAISS_INDEX_PATH, MANIFEST_PATH, MIN_COSINE_SCORE, TOP_K
from rag.embeddings import BiomedicalEmbedder, get_embedder
from rag.ingest import build_index


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    section: str
    source_file: str
    text: str
    score: float
    token_count: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "section": self.section,
            "source_file": self.source_file,
            "score": round(self.score, 4),
            "token_count": self.token_count,
            "corpus": "who_static",
        }


class WhoFaissRetriever:
    """Exact cosine search (FAISS IndexFlatIP on L2-normalized vectors)."""

    def __init__(self, embedder: BiomedicalEmbedder | None = None):
        self.embedder = embedder or get_embedder()
        self.chunks: List[Dict[str, Any]] = []
        self.manifest: Dict[str, Any] = {}
        self._faiss_index = None
        self._numpy_index: Optional[np.ndarray] = None
        self._ready = False

    def ensure_ready(self) -> Dict[str, Any]:
        if self._ready and self.chunks:
            return self.manifest
        self.manifest = build_index(force=False)
        self.chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        try:
            import faiss

            if FAISS_INDEX_PATH.exists():
                self._faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
            else:
                self._faiss_index = None
        except Exception as exc:
            print(f"[rag] FAISS load failed, using numpy exact search: {exc}")
            self._faiss_index = None
        npy_path = FAISS_INDEX_PATH.with_suffix(".npy")
        if self._faiss_index is None:
            if not npy_path.exists():
                raise FileNotFoundError("WHO vector index is missing. Run scripts/build_index.py")
            self._numpy_index = np.load(npy_path)
        self._ready = True
        return self.manifest

    def search(
        self,
        english_query: str,
        top_k: int = TOP_K,
        min_score: float = MIN_COSINE_SCORE,
    ) -> List[RetrievedChunk]:
        self.ensure_ready()
        query_vec = self.embedder.encode_query(english_query)
        scores, indices = self._search_vectors(query_vec, top_k=max(top_k, 1))
        results: List[RetrievedChunk] = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if score < min_score:
                continue
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.get("chunk_id", str(idx)),
                    title=chunk.get("title") or chunk.get("doc_id") or "WHO guidance",
                    section=chunk.get("section") or "",
                    source_file=chunk.get("source_file") or "",
                    text=chunk.get("text") or "",
                    score=float(score),
                    token_count=int(chunk.get("token_count") or 0),
                )
            )
        return results

    def _search_vectors(self, query_vec: np.ndarray, top_k: int):
        query = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, top_k)
            return scores[0].tolist(), indices[0].tolist()
        matrix = self._numpy_index
        hits = matrix @ query_vec
        top = np.argsort(hits)[::-1][:top_k]
        return hits[top].tolist(), top.tolist()

    def status(self) -> Dict[str, Any]:
        try:
            self.ensure_ready()
            backend = "faiss_flat_ip" if self._faiss_index is not None else "numpy_exact_ip"
            return {
                "ready": True,
                "chunk_count": len(self.chunks),
                "embedding_model": self.manifest.get("embedding_model"),
                "index_backend": backend,
                "index_type": "flat_exact",
                "rerank": False,
                "corpus": "who_static_preloaded",
                "user_uploads_indexed": False,
            }
        except Exception as exc:
            return {"ready": False, "error": str(exc), "corpus": "who_static_preloaded"}
