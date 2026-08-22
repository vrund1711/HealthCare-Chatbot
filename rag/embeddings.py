"""Domain-specific English embeddings for the WHO corpus.

Choice: PubMedBERT via Sentence-Transformers (MS MARCO retrieval checkpoint).
Trade-off vs a multilingual embedding model: medical precision in English,
so queries are translated to English before embedding.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence

import numpy as np

from rag.config import EMBEDDING_MODEL, EMBEDDING_MODEL_FALLBACK


class BiomedicalEmbedder:
    """L2-normalized PubMedBERT embeddings for exact cosine search."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or EMBEDDING_MODEL
        self._model = None

    @property
    def tokenizer(self):
        model = self._load()
        return getattr(model, "tokenizer", None)

    def _load(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        last_error = None
        for name in (self.model_name, EMBEDDING_MODEL_FALLBACK):
            try:
                print(f"[rag] loading embedding model: {name}")
                self._model = SentenceTransformer(name)
                self.model_name = name
                return self._model
            except Exception as exc:
                last_error = exc
                print(f"[rag] could not load {name}: {exc}")
        raise RuntimeError(
            "Could not load PubMedBERT sentence-transformer. "
            "Install sentence-transformers and retry."
        ) from last_error

    @property
    def dimension(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 8,
        )
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> BiomedicalEmbedder:
    return BiomedicalEmbedder()
