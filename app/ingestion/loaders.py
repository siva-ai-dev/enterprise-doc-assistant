"""Turn PDF, Word, Excel, image and text files into LangChain Documents.

Each Document carries metadata (doc_id, source, page/sheet/section,
extraction method) so answers can cite exactly where they came from.
"""
import logging
from pathlib import Path

import docx
import openpyxl
from langchain_core.documents import Document
from pypdf import PdfReader

from app.config import get_settings
from app.ingestion import ocr

log = logging.getLogger(__name__)

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SUPPORTED_EXT = {".pdf", ".docx", ".xlsx", ".xlsm", ".txt", ".md", ".csv"} | IMAGE_EXT


class UnsupportedFileType(ValueError):
    pass


def load_document(path: Path, doc_id: str, source_name: str | None = None) -> list[Document]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise UnsupportedFileType(f"Unsupported file type: {ext}")

    meta = {"doc_id": doc_id, "source": source_name or path.name, "file_type": ext.lstrip(".")}

    if ext == ".pdf":
        docs = _load_pdf(path, meta)
    elif ext == ".docx":
        docs = _load_docx(path, meta)
    elif ext in {".xlsx", ".xlsm"}:
        docs = _load_excel(path, meta)
    elif ext in IMAGE_EXT:
        docs = [Document(page_content=ocr.ocr_image_file(path), metadata={**meta, "page": 1, "extraction": "ocr"})]
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        docs = [Document(page_content=text, metadata={**meta, "extraction": "text"})]

    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    log.info("Loaded %s: %d sections", path.name, len(docs))
    return docs


# --------------------------------------------------------------------------- PDF
def _load_pdf(path: Path, meta: dict) -> list[Document]:
    s = get_settings()
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        method = "text"
        if len(text.strip()) < s.ocr_min_chars_per_page:
            # Little or no text layer -> scanned page, fall back to OCR.
            try:
                text = ocr.ocr_pdf_page(path, i)
                method = "ocr"
            except Exception as exc:  # OCR binaries missing, corrupt page, etc.
                log.warning("OCR failed on %s page %d: %s", path.name, i, exc)
        docs.append(Document(page_content=text, metadata={**meta, "page": i, "extraction": method}))
    return docs


# -------------------------------------------------------------------------- Word
def _load_docx(path: Path, meta: dict) -> list[Document]:
    """Split by headings so each section keeps its title as context."""
    d = docx.Document(str(path))
    docs: list[Document] = []
    heading, buf = "Introduction", []

    def flush():
        if buf:
            docs.append(Document(
                page_content=f"{heading}\n\n" + "\n".join(buf),
                metadata={**meta, "section": heading, "extraction": "text"},
            ))

    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style is not None and para.style.name.lower().startswith("heading"):
            flush()
            heading, buf = text, []
        else:
            buf.append(text)
    flush()

    for t_idx, table in enumerate(d.tables, start=1):
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        docs.append(Document(
            page_content=f"Table {t_idx}\n" + "\n".join(rows),
            metadata={**meta, "section": f"Table {t_idx}", "extraction": "table"},
        ))
    return docs


# ------------------------------------------------------------------------- Excel
def _load_excel(path: Path, meta: dict) -> list[Document]:
    """Each row becomes 'header: value' pairs so the LLM sees column meaning."""
    s = get_settings()
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    docs = []
    for ws in wb.worksheets:
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            continue
        header = [str(h).strip() if h is not None else f"col_{i+1}" for i, h in enumerate(header)]

        batch, start_row = [], 2
        for r_idx, row in enumerate(rows, start=2):
            if row is None or all(v is None for v in row):
                continue
            pairs = [f"{h}: {v}" for h, v in zip(header, row, strict=False) if v is not None]
            batch.append(f"Row {r_idx}: " + "; ".join(pairs))
            if len(batch) >= s.excel_rows_per_doc:
                docs.append(_sheet_doc(ws.title, batch, start_row, r_idx, meta))
                batch, start_row = [], r_idx + 1
        if batch:
            docs.append(_sheet_doc(ws.title, batch, start_row, r_idx, meta))
    wb.close()
    return docs


def _sheet_doc(sheet: str, lines: list[str], start: int, end: int, meta: dict) -> Document:
    return Document(
        page_content=f"Sheet: {sheet}\n" + "\n".join(lines),
        metadata={**meta, "sheet": sheet, "row_start": start, "row_end": end, "extraction": "table"},
    )
