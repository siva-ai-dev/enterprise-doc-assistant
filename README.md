# Enterprise Document Processing & Virtual Assistant

Upload PDF, Word, Excel or scanned files. The service:

- extracts the text, using OCR for scanned pages
- chunks and embeds it into FAISS, ChromaDB or Pinecone
- classifies, summarizes and extracts key-value fields with an LLM
- answers questions with cited, hallucination-checked RAG
- runs a tool-calling virtual assistant for multi-step questions

**Stack:** Python · LangChain · OpenAI / Azure OpenAI · RAG · FAISS · ChromaDB · Pinecone · Tesseract OCR · FastAPI · Docker · GitHub Actions

## Architecture

```
            ┌──────────── POST /documents ─────────────┐
 upload ──► │ loaders.py   PDF (text layer → OCR fallback)│
            │              DOCX (by heading + tables)     │
            │              XLSX (header:value rows)       │
            │              Images (Tesseract OCR)         │
            │ chunking.py  Recursive splitter + chunk IDs │
            │ store.py     Embeddings → FAISS/Chroma/Pinecone
            │ analysis.py  classify · summarize · extract │
            └─────────────────────────────────────────────┘
 POST /qa ──► condense follow-up → MMR retrieval → cited answer
              → validation (citation check + LLM grounding judge)
              → retry with stricter prompt → safe fallback
 POST /assistant/chat ──► tool-calling agent loop
              tools: list_documents, search_documents, answer_question,
                     get_document_summary, get_extracted_fields
```

## Project layout

```
app/
  config.py            settings from .env
  llm.py               OpenAI / Azure OpenAI factory
  ingestion/
    loaders.py         per-format extraction with metadata
    ocr.py             Tesseract + image preprocessing
    chunking.py        splitting, stable chunk IDs
    pipeline.py        save → extract → chunk → index → analyze, dedupe
  vectorstore/store.py pluggable FAISS / Chroma / Pinecone
  processing/analysis.py  structured-output classification, summary, KV
  rag/qa.py            retrieval, prompting, citations
  rag/validation.py    hallucination checks
  agent/assistant.py   virtual assistant (tool calling + sessions)
  registry.py          document metadata store (JSON)
  main.py              FastAPI endpoints
tests/                 offline tests (fake LLM + embeddings)
```

## Run locally

```bash
# System deps for OCR: tesseract + poppler
#   macOS:  brew install tesseract poppler
#   Ubuntu: sudo apt install tesseract-ocr poppler-utils
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY (or the Azure settings)
uvicorn app.main:app --reload
```

The interactive API docs are at http://localhost:8000/docs.

### Docker

```bash
cp .env.example .env && docker compose up --build
```

## Usage

```bash
# 1. Upload a file (classification, summary and fields are returned)
curl -F "file=@vendor_contract.pdf" http://localhost:8000/documents

# 2. Ask a question (optionally limited to doc_ids)
curl -X POST http://localhost:8000/qa -H "Content-Type: application/json" \
  -d '{"question": "What are the payment terms?"}'

# 3. Chat with the assistant (reuse session_id for follow-ups)
curl -X POST http://localhost:8000/assistant/chat -H "Content-Type: application/json" \
  -d '{"message": "Compare the termination clauses across all contracts"}'
```

Example `/qa` response:

```json
{
  "answer": "Invoices are payable within 45 days of receipt [1].",
  "standalone_question": "What are the payment terms?",
  "citations": [{"index": 1, "source": "vendor_contract.pdf", "page": 3, "snippet": "..."}],
  "validation": {"passed": true, "grounding_score": 1.0, "citation_ok": true, "unsupported_claims": []}
}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | health and config |
| POST | /documents?analyze=true | upload and ingest |
| GET | /documents, /documents/{id} | list documents, or get one with its analysis |
| POST | /documents/{id}/analyze | re-run the LLM analysis |
| DELETE | /documents/{id} | remove a document and its vectors |
| POST | /search | raw semantic search with scores |
| POST | /qa | validated RAG answer with citations |
| POST | /assistant/chat | virtual assistant |
| DELETE | /assistant/sessions/{id} | clear a chat session |

## Switching vector stores

Set `VECTOR_STORE` to one of these:

- `faiss` (default) stores the index on local disk.
- `chroma` uses a persistent local collection.
- `pinecone` uses a managed index. Create the index first with dimension 1536 (for `text-embedding-3-small`) and metric cosine, then set `PINECONE_API_KEY` and `PINECONE_INDEX`.

## How hallucinations are reduced

1. The prompt allows only context-based answers, requires a `[n]` citation on every claim, and uses a fixed "not found" reply.
2. MMR retrieval returns diverse passages instead of near-duplicates. Follow-up questions are rewritten into standalone ones before retrieval.
3. A deterministic check confirms that the answer has citations and that each one points to a real passage.
4. An LLM judge scores how well the context supports the claims (`MIN_GROUNDING_SCORE`).
5. If validation fails, the answer is regenerated with a stricter prompt. If it fails again, the service returns the safe fallback along with the closest sources.

## Tests

```bash
pytest -q      # no API key needed
```

## Production notes

- Replace the JSON registry with Postgres. Move the agent sessions to Redis.
- Run ingestion as a background job (Celery or a queue) for large files, and return `202` with a status URL.
- FAISS on disk suits a single replica. Use Chroma server or Pinecone when scaling horizontally.
- Turn on `API_KEY`, or put the service behind an API gateway or OAuth.
