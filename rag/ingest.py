"""One-time WHO corpus ingest: chunk → PubMedBERT embed → FAISS flat index.

The corpus is static and single-tenant. A flat (exact) FAISS index is used
instead of ChromaDB because we do not need metadata filters, multi-tenancy,
or frequent writes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from rag.chunker import chunk_markdown
from rag.config import (
    CHUNKS_PATH,
    CORPUS_DIR,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    MANIFEST_PATH,
    SKIP_CORPUS_FILES,
)
from rag.embeddings import BiomedicalEmbedder, get_embedder


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def corpus_fingerprint(corpus_dir: Path = CORPUS_DIR) -> str:
    hasher = hashlib.sha256()
    files = sorted(
        path for path in corpus_dir.glob("*.md") if path.name not in SKIP_CORPUS_FILES
    )
    for path in files:
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def load_who_documents(corpus_dir: Path = CORPUS_DIR) -> List[Dict[str, str]]:
    documents = []
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name in SKIP_CORPUS_FILES:
            continue
        documents.append(
            {
                "doc_id": path.stem,
                "source_file": path.name,
                "text": path.read_text(encoding="utf-8"),
            }
        )
    if not documents:
        raise FileNotFoundError(f"No WHO markdown files found in {corpus_dir}")
    return documents


def build_chunks(embedder: BiomedicalEmbedder | None = None) -> List[Dict[str, Any]]:
    embedder = embedder or get_embedder()
    tokenizer = embedder.tokenizer
    chunks: List[Dict[str, Any]] = []
    for doc in load_who_documents():
        chunks.extend(
            chunk_markdown(
                doc["text"],
                doc_id=doc["doc_id"],
                source_file=doc["source_file"],
                tokenizer=tokenizer,
            )
        )
    if not chunks:
        raise RuntimeError("WHO corpus produced zero chunks")
    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = f"{chunk['doc_id']}-{index:04d}"
    return chunks


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_faiss_index(vectors: np.ndarray, path: Path = FAISS_INDEX_PATH) -> str:
    """Persist an exact inner-product index (cosine, because vectors are normalized)."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import faiss

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        faiss.write_index(index, str(path))
        return "faiss_flat_ip"
    except Exception as exc:
        print(f"[rag] FAISS unavailable ({exc}); saving numpy exact-search matrix")
        np.save(path.with_suffix(".npy"), np.ascontiguousarray(vectors, dtype="float32"))
        return "numpy_exact_ip"


def build_index(force: bool = False) -> Dict[str, Any]:
    embedder = get_embedder()
    fingerprint = corpus_fingerprint()
    if MANIFEST_PATH.exists() and not force:
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            index_exists = FAISS_INDEX_PATH.exists() or FAISS_INDEX_PATH.with_suffix(".npy").exists()
            if (
                manifest.get("corpus_fingerprint") == fingerprint
                and manifest.get("embedding_model") == embedder.model_name
                and CHUNKS_PATH.exists()
                and index_exists
            ):
                print("[rag] FAISS WHO index is up to date")
                return manifest
        except (OSError, json.JSONDecodeError):
            pass

    print("[rag] building WHO FAISS index (static corpus, one-time setup)")
    chunks = build_chunks(embedder)
    vectors = embedder.encode([chunk["text"] for chunk in chunks])
    backend = save_faiss_index(vectors)
    _write_json(CHUNKS_PATH, chunks)
    manifest = {
        "built_at": _utc_now(),
        "corpus": "who_static_preloaded",
        "not_user_upload": True,
        "embedding_model": embedder.model_name,
        "embedding_dim": int(vectors.shape[1]),
        "chunk_count": len(chunks),
        "index_backend": backend,
        "index_type": "flat_exact",
        "similarity": "cosine_via_inner_product",
        "rerank": False,
        "corpus_fingerprint": fingerprint,
    }
    _write_json(MANIFEST_PATH, manifest)
    print(
        f"[rag] indexed {len(chunks)} WHO chunks "
        f"({backend}, dim={vectors.shape[1]}, model={embedder.model_name})"
    )
    return manifest
