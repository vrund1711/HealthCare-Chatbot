# WHO-grounded RAG (static corpus) — not DocuMind

One-line pitch: multilingual healthcare chatbot using RAG grounded in a
**static, pre-loaded WHO document corpus** (not user-uploaded). It retrieves
relevant WHO passages with biomedical embeddings + exact FAISS search, then
answers symptom/health questions and explains lab reports.

## Distinction from DocuMind (say this first)

| | This project | DocuMind-style RAG |
| --- | --- | --- |
| Corpus | Fixed WHO fact sheets loaded **once** into the backend | User uploads documents at runtime |
| Vector DB | FAISS **flat/exact** index | ChromaDB (metadata filters, multi-tenant, frequent writes) |
| Embeddings | PubMedBERT via Sentence-Transformers | General-purpose embeddings |
| Multilingual | Translate → embed in English → translate answer back | Often a multilingual embedding model |
| Retrieval | Single-stage cosine/IP, **no rerank** | Often retrieve + rerank for an open-ended corpus |
| Lab reports | Query context only; **never written into FAISS** | Uploaded files become the corpus |

If you skip this table in a viva, the project sounds like a copy-paste of DocuMind.

## Setup (one-time)

WHO markdown in `corpus/who/` → structure-aware chunk (~300–500 tokens,
12% overlap, split on `##` / `###`) → embed with PubMedBERT → store in
FAISS `IndexFlatIP` (vectors L2-normalized ⇒ cosine).

Build explicitly:

```text
python scripts/build_index.py
```

The Flask app also builds the index on first use if it is missing.

## Query time

1. Detect language (Gujarati/Devanagari script, else session language).
2. Translate query to English (Groq) if needed.
3. Embed with the **same** PubMedBERT model.
4. FAISS exact search (cosine via inner product). Top-k, no reranker.
5. Generate an answer **grounded in retrieved WHO chunks**.
6. Translate the answer back to the user's language.

## Tool choices (and what not to reuse from DocuMind)

### FAISS flat/exact instead of ChromaDB

ChromaDB is strong at multi-tenancy, frequent writes, and metadata
filtering. This product has none of those problems: one tenant, one
static corpus, read-heavy search. A flat index does exact search (no ANN
approximation error), which matters for medical retrieval at this size
(~tens to low hundreds of chunks).

If FAISS wheels fail on a machine, the code falls back to a NumPy
exact inner-product search. Same math, no approximation.

### PubMedBERT instead of a general embedding model

`pritamdeka/S-PubMedBert-MS-MARCO` is PubMedBERT fine-tuned for semantic
search. It understands symptom–disease and lab terminology better than
MiniLM/E5.

**Important correction vs saying "we use BioBERT":** raw BioBERT/PubMedBERT
are masked language models. Mean-pooling them without a retrieval
objective is a weak retriever. The resume line should be:

> PubMedBERT via Sentence-Transformers (MS MARCO retrieval checkpoint),
> not a raw BioBERT MLM.

### Translate-then-embed instead of multilingual embeddings

PubMedBERT has no multilingual understanding. Multilingual clinical
BERT variants are immature for Hindi/Gujarati. Translation into English
before embedding prioritizes medical precision over raw speed.

### No reranker

The WHO corpus is small and topically focused. A cross-encoder rerank
adds latency/cost that DocuMind needs for an open-ended user corpus.
Here, exact top-k cosine is enough. If the corpus later grows to many
thousands of chunks, add a MiniLM cross-encoder as a second stage.

## What this implementation deliberately does not do

- Does **not** index patient-uploaded lab PDFs into the vector DB.
- Does **not** claim a diagnosis or recommend medicines.
- Does **not** scrape WHO PDFs verbatim; the corpus is curated,
  sectioned summaries of public WHO guidance (see `corpus/who/SOURCES.md`).

## Files

- `corpus/who/*.md` — static knowledge base
- `rag/chunker.py` — heading-aware 300–500 token windows
- `rag/embeddings.py` — PubMedBERT sentence encoder
- `rag/ingest.py` / `scripts/build_index.py` — one-time index build
- `rag/retriever.py` — FAISS `IndexFlatIP`
- `rag/translator.py` — detect + translate
- `rag/pipeline.py` — full query path
