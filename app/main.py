"""FastAPI application exposing ingestion, search, QA and the virtual assistant.

Endpoints are plain `def` so FastAPI runs blocking LLM/OCR work in its threadpool.
Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
import logging
import time
import uuid

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.ingestion.loaders import UnsupportedFileType
from app.rag.qa import history_from_pairs
from app.schemas import ChatRequest, ChatResponse, QARequest, QAResponse, SearchRequest
from app.services import Services, get_services

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="Enterprise Document Processing & Virtual Assistant", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path,
             response.status_code, (time.perf_counter() - start) * 1000)
    return response


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in {"chunk_ids", "path", "file_hash"}}


# --------------------------------------------------------------------- health
@app.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "llm_provider": s.llm_provider, "vector_store": s.vector_store}


# ------------------------------------------------------------------ documents
@app.post("/documents", dependencies=[Depends(require_api_key)])
def upload_document(
    file: UploadFile = File(...),
    analyze: bool = Query(True, description="Run classification, summary and key-value extraction"),
    svc: Services = Depends(get_services),
):
    content = file.file.read()
    try:
        rec = svc.ingestion.ingest(content, file.filename or "upload", analyze=analyze)
    except UnsupportedFileType as exc:
        raise HTTPException(415, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return _public(rec)


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_documents(svc: Services = Depends(get_services)):
    return [_public(r) for r in svc.registry.list()]


@app.get("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
def get_document(doc_id: str, svc: Services = Depends(get_services)):
    rec = svc.registry.get(doc_id)
    if not rec:
        raise HTTPException(404, "Document not found")
    return _public(rec)


@app.post("/documents/{doc_id}/analyze", dependencies=[Depends(require_api_key)])
def analyze_document(doc_id: str, svc: Services = Depends(get_services)):
    try:
        return _public(svc.ingestion.reanalyze(doc_id))
    except KeyError:
        raise HTTPException(404, "Document not found")


@app.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
def delete_document(doc_id: str, svc: Services = Depends(get_services)):
    if not svc.ingestion.delete(doc_id):
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}


# --------------------------------------------------------------- search / QA
@app.post("/search", dependencies=[Depends(require_api_key)])
def search(req: SearchRequest, svc: Services = Depends(get_services)):
    hits = svc.store.search_with_scores(req.query, k=req.k, doc_ids=req.doc_ids)
    return [{"score": round(score, 4), "metadata": d.metadata, "text": d.page_content} for d, score in hits]


@app.post("/qa", response_model=QAResponse, dependencies=[Depends(require_api_key)])
def question_answer(req: QARequest, svc: Services = Depends(get_services)):
    history = history_from_pairs(req.history) if req.history else None
    return svc.rag.answer(req.question, doc_ids=req.doc_ids, history=history, validate=req.validate_answer)


# ------------------------------------------------------------ virtual assistant
@app.post("/assistant/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
def assistant_chat(req: ChatRequest, svc: Services = Depends(get_services)):
    return svc.assistant.chat(req.session_id or uuid.uuid4().hex, req.message)


@app.delete("/assistant/sessions/{session_id}", dependencies=[Depends(require_api_key)])
def reset_session(session_id: str, svc: Services = Depends(get_services)):
    svc.assistant.reset(session_id)
    return {"reset": session_id}
