"""Wires all services together once (simple dependency container)."""
from functools import lru_cache

from app.agent.assistant import VirtualAssistant
from app.config import get_settings
from app.ingestion.pipeline import IngestionService
from app.llm import get_chat_model, get_embeddings
from app.processing.analysis import DocumentAnalyzer
from app.rag.qa import RAGService
from app.rag.validation import ResponseValidator
from app.registry import DocumentRegistry
from app.vectorstore.store import VectorStoreManager


class Services:
    def __init__(self):
        s = get_settings()
        llm = get_chat_model()
        self.registry = DocumentRegistry(s.registry_path)
        self.store = VectorStoreManager(get_embeddings())
        self.ingestion = IngestionService(self.store, self.registry, DocumentAnalyzer(llm))
        self.rag = RAGService(self.store, llm, ResponseValidator(llm, s.min_grounding_score))
        self.assistant = VirtualAssistant(llm, self.rag, self.registry)


@lru_cache
def get_services() -> Services:
    return Services()
