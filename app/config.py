"""Central configuration, loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- LLM provider -------------------------------------------------
    llm_provider: Literal["openai", "azure"] = "openai"

    openai_api_key: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    azure_openai_endpoint: str | None = None
    azure_openai_api_key: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_chat_deployment: str | None = None
    azure_embedding_deployment: str | None = None

    # ---- Vector store -------------------------------------------------
    vector_store: Literal["faiss", "chroma", "pinecone"] = "faiss"
    data_dir: Path = Path("./data")
    chroma_collection: str = "enterprise_docs"
    pinecone_api_key: str | None = None
    pinecone_index: str = "enterprise-docs"

    # ---- Ingestion ----------------------------------------------------
    chunk_size: int = 1000
    chunk_overlap: int = 150
    excel_rows_per_doc: int = 40
    ocr_lang: str = "eng"
    ocr_dpi: int = 300
    ocr_min_chars_per_page: int = 25  # below this a PDF page is treated as scanned
    max_upload_mb: int = 25

    # ---- Retrieval / QA -----------------------------------------------
    retrieval_k: int = 5
    retrieval_fetch_k: int = 20
    use_mmr: bool = True
    min_grounding_score: float = 0.6
    max_context_chars_for_analysis: int = 12000

    # ---- Agent --------------------------------------------------------
    agent_max_iterations: int = 6
    session_max_messages: int = 20

    # ---- API security -------------------------------------------------
    api_key: str | None = None  # if set, clients must send X-API-Key

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectorstore"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.json"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    s.vector_dir.mkdir(parents=True, exist_ok=True)
    return s
