"""End-to-end ingestion: save -> extract (text/OCR) -> chunk -> embed -> index -> analyze."""
import hashlib
import logging
import re
import uuid
from pathlib import Path

from app.config import get_settings
from app.ingestion.chunking import chunk_documents
from app.ingestion.loaders import SUPPORTED_EXT, UnsupportedFileType, load_document
from app.processing.analysis import DocumentAnalyzer
from app.registry import DocumentRegistry
from app.vectorstore.store import VectorStoreManager

log = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)[:150] or "upload"


class IngestionService:
    def __init__(self, store: VectorStoreManager, registry: DocumentRegistry, analyzer: DocumentAnalyzer):
        self.s = get_settings()
        self.store = store
        self.registry = registry
        self.analyzer = analyzer

    def ingest(self, content: bytes, filename: str, analyze: bool = True) -> dict:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXT:
            raise UnsupportedFileType(f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXT)}")
        if len(content) > self.s.max_upload_mb * 1024 * 1024:
            raise ValueError(f"File exceeds {self.s.max_upload_mb} MB limit")

        file_hash = hashlib.sha256(content).hexdigest()
        if existing := self.registry.find_by_hash(file_hash):
            log.info("Duplicate upload of %s, returning existing doc", filename)
            return {**existing, "duplicate": True}

        doc_id = uuid.uuid4().hex[:12]
        path = self.s.upload_dir / f"{doc_id}_{_safe_name(filename)}"
        path.write_bytes(content)
        self.registry.upsert(doc_id, filename=filename, path=str(path), file_hash=file_hash, status="processing")

        try:
            sections = load_document(path, doc_id, source_name=filename)
            if not sections:
                raise ValueError("No text could be extracted (empty or unreadable document)")
            chunks = chunk_documents(sections)
            chunk_ids = self.store.add_documents(chunks)
            ocr_pages = sum(1 for d in sections if d.metadata.get("extraction") == "ocr")

            record = self.registry.upsert(
                doc_id, status="indexed", num_sections=len(sections),
                num_chunks=len(chunks), ocr_sections=ocr_pages, chunk_ids=chunk_ids,
            )
            if analyze:
                record = self.registry.upsert(doc_id, **self.analyzer.analyze(sections), status="analyzed")
            return record
        except Exception as exc:
            log.exception("Ingestion failed for %s", filename)
            self.registry.upsert(doc_id, status="failed", error=str(exc))
            raise

    def reanalyze(self, doc_id: str) -> dict:
        rec = self.registry.get(doc_id)
        if not rec:
            raise KeyError(doc_id)
        sections = load_document(Path(rec["path"]), doc_id, source_name=rec["filename"])
        return self.registry.upsert(doc_id, **self.analyzer.analyze(sections), status="analyzed")

    def delete(self, doc_id: str) -> bool:
        rec = self.registry.get(doc_id)
        if not rec:
            return False
        self.store.delete(rec.get("chunk_ids", []))
        Path(rec["path"]).unlink(missing_ok=True)
        self.registry.delete(doc_id)
        return True
