"""One-time setup: WHO docs → chunks → PubMedBERT embeddings → FAISS flat index.

Run from the project root:

    python scripts/build_index.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.ingest import build_index


if __name__ == "__main__":
    manifest = build_index(force="--force" in sys.argv)
    print("WHO FAISS index ready:")
    for key, value in manifest.items():
        print(f"  {key}: {value}")
