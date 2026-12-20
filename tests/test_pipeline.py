"""Offline tests: no API keys needed (fake embeddings + fake chat model)."""
import io

import docx
import openpyxl
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VECTOR_STORE", "faiss")
    monkeypatch.setenv("USE_MMR", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_docx(path):
    d = docx.Document()
    d.add_heading("Payment Terms", level=1)
    d.add_paragraph("Invoices are payable within 45 days of receipt.")
    d.add_heading("Termination", level=1)
    d.add_paragraph("Either party may terminate with 30 days written notice.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Vendor", "Amount"
    t.cell(1, 0).text, t.cell(1, 1).text = "Acme Corp", "12,500 USD"
    d.save(path)


def make_xlsx(path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Invoices"
    ws.append(["Invoice", "Vendor", "Total"])
    ws.append(["INV-001", "Acme", 1200])
    ws.append(["INV-002", "Globex", 880])
    wb.save(path)


def test_docx_loader_splits_by_heading(tmp_path):
    from app.ingestion.loaders import load_document

    p = tmp_path / "contract.docx"
    make_docx(p)
    docs = load_document(p, "d1")
    sections = [d.metadata["section"] for d in docs]
    assert "Payment Terms" in sections and "Termination" in sections and "Table 1" in sections
    assert "45 days" in next(d.page_content for d in docs if d.metadata["section"] == "Payment Terms")


def test_excel_loader_keeps_headers(tmp_path):
    from app.ingestion.loaders import load_document

    p = tmp_path / "inv.xlsx"
    make_xlsx(p)
    docs = load_document(p, "d2")
    assert docs[0].metadata["sheet"] == "Invoices"
    assert "Invoice: INV-001; Vendor: Acme; Total: 1200" in docs[0].page_content


def test_chunking_assigns_ids(tmp_path):
    from langchain_core.documents import Document

    from app.ingestion.chunking import chunk_documents

    chunks = chunk_documents([Document(page_content="word " * 2000, metadata={"doc_id": "x"})])
    assert len(chunks) > 1
    assert chunks[0].metadata["chunk_id"] == "x:0"


def test_citation_check():
    from app.rag.validation import NOT_FOUND, check_citations

    assert check_citations("Due in 45 days [1].", 3) == (True, [1])
    assert check_citations("Due in 45 days [7].", 3)[0] is False
    assert check_citations("Due in 45 days.", 3)[0] is False
    assert check_citations(NOT_FOUND, 3)[0] is True


def test_vector_store_filter_and_delete(tmp_path):
    from langchain_core.documents import Document

    from app.vectorstore.store import VectorStoreManager

    store = VectorStoreManager(DeterministicFakeEmbedding(size=64))
    store.add_documents([
        Document(page_content="alpha", metadata={"doc_id": "a", "chunk_id": "a:0"}),
        Document(page_content="beta", metadata={"doc_id": "b", "chunk_id": "b:0"}),
    ])
    hits = store.search("alpha", k=5, doc_ids=["b"])
    assert {h.metadata["doc_id"] for h in hits} == {"b"}
    store.delete(["b:0"])
    assert store.search("beta", k=5, doc_ids=["b"]) == []


class FakeServices:
    """Real ingestion/RAG wiring with fake models."""

    def __init__(self):
        from app.ingestion.pipeline import IngestionService
        from app.rag.qa import RAGService
        from app.registry import DocumentRegistry
        from app.vectorstore.store import VectorStoreManager

        s = get_settings()
        llm = GenericFakeChatModel(messages=iter([AIMessage("Invoices are payable within 45 days [1].")] * 10))
        self.registry = DocumentRegistry(s.registry_path)
        self.store = VectorStoreManager(DeterministicFakeEmbedding(size=64))
        self.ingestion = IngestionService(self.store, self.registry, analyzer=None)
        self.rag = RAGService(self.store, llm, validator=None)


def test_api_upload_and_qa(tmp_path):
    from app.main import app
    from app.services import get_services

    fake = FakeServices()
    app.dependency_overrides[get_services] = lambda: fake
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"

    p = tmp_path / "contract.docx"
    make_docx(p)
    r = client.post("/documents?analyze=false",
                    files={"file": ("contract.docx", p.read_bytes(), "application/octet-stream")})
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["status"] == "indexed" and doc["num_chunks"] >= 3

    # duplicate detection
    r2 = client.post("/documents?analyze=false",
                     files={"file": ("contract.docx", p.read_bytes(), "application/octet-stream")})
    assert r2.json()["duplicate"] is True

    qa = client.post("/qa", json={"question": "What are the payment terms?", "validate_answer": False}).json()
    assert "45 days" in qa["answer"] and qa["citations"]

    bad = client.post("/documents", files={"file": ("x.exe", io.BytesIO(b"x"), "application/octet-stream")})
    assert bad.status_code == 415

    assert client.delete(f"/documents/{doc['doc_id']}").status_code == 200
    app.dependency_overrides.clear()
