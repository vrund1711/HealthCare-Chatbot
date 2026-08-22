# Healthcare Chatbot (WHO-grounded RAG)

Multilingual healthcare chatbot using **RAG grounded in a static, pre-loaded WHO document corpus** (not user-uploaded). It retrieves relevant WHO passages with biomedical semantic search, then answers symptom/health questions and explains lab reports.

This is **not** a DocuMind-style product. DocuMind indexes whatever the user uploads. This app loads a **fixed WHO corpus once** into the backend. Patient lab PDFs are query context only — they are never written into FAISS.

## Why these tools (vs DocuMind)

| Component | Choice | Why |
| --- | --- | --- |
| Vector DB | FAISS flat / exact (`IndexFlatIP`) | Static, read-heavy, single-tenant corpus. No need for ChromaDB metadata filters, multi-tenancy, or frequent writes. Exact search avoids ANN error at this corpus size. |
| Embedding | PubMedBERT via Sentence-Transformers (`pritamdeka/S-PubMedBert-MS-MARCO`) | Biomedical retrieval model. Better symptom–disease and lab terminology than general MiniLM/E5. English-only, so we translate first. |
| Multilingual | Translate → embed → translate back | PubMedBERT has no multilingual understanding. Multilingual clinical BERT for Hindi/Gujarati is weak; translation is more reliable. |
| Retrieval | Single-stage cosine (no rerank) | Corpus is small and focused. A reranker is extra latency that an open-ended user corpus needs; this one does not. |

**Do not say “we use raw BioBERT.”** Raw BioBERT is a masked language model. This project uses a **PubMedBERT sentence encoder** trained for semantic search.

Full viva notes: `docs/RAG_ARCHITECTURE.md`.

## Query flow

1. Detect language (Gujarati/Devanagari script, else session language).
2. Translate the query to English.
3. Embed with PubMedBERT.
4. Exact FAISS search over the WHO index.
5. Generate an answer grounded in retrieved chunks (Groq Llama 3.3).
6. Translate the answer back to the user language.

## One-time index build

```text
pip install -r requirements.txt
python scripts/build_index.py
```

The first run downloads the PubMedBERT model. The Flask app also builds the index on first use if it is missing.

## Run

```text
python app.py
```

Open `http://127.0.0.1:5001`. Copy `.env.example` to `.env` and set `GROQ_API_KEY`.

## What is indexed vs what is not

- Indexed: `corpus/who/*.md` (curated WHO public-health summaries).
- Not indexed: user lab reports, chat history, profile data.

## Stack

- Backend: Python, Flask
- LLM: Groq (`openai/gpt-oss-120b`, with Qwen / gpt-oss-20b fallback)
- RAG: PubMedBERT + FAISS + static WHO corpus
- Storage: MongoDB, with local JSON fallback
