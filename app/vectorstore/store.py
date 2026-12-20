"""Pluggable vector store: FAISS (local), ChromaDB (local persistent) or Pinecone (managed).

Switch with VECTOR_STORE=faiss|chroma|pinecone. All three expose the same
methods to the rest of the app.
"""
import logging
import threading

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import get_settings

log = logging.getLogger(__name__)


class VectorStoreManager:
    def __init__(self, embeddings: Embeddings):
        self.s = get_settings()
        self.embeddings = embeddings
        self.backend = self.s.vector_store
        self._lock = threading.Lock()
        self._store = self._init_store()

    # ------------------------------------------------------------------ init
    def _init_store(self):
        if self.backend == "chroma":
            from langchain_chroma import Chroma

            return Chroma(
                collection_name=self.s.chroma_collection,
                embedding_function=self.embeddings,
                persist_directory=str(self.s.vector_dir / "chroma"),
            )

        if self.backend == "pinecone":
            from langchain_pinecone import PineconeVectorStore
            from pinecone import Pinecone

            # Index must already exist with dimension matching the embedding model
            # (1536 for text-embedding-3-small).
            pc = Pinecone(api_key=self.s.pinecone_api_key)
            return PineconeVectorStore(index=pc.Index(self.s.pinecone_index), embedding=self.embeddings)

        # FAISS: loaded lazily, created on first insert.
        from langchain_community.vectorstores import FAISS

        path = self.s.vector_dir / "faiss"
        if (path / "index.faiss").exists():
            # Safe: we only ever load an index this service wrote itself.
            return FAISS.load_local(str(path), self.embeddings, allow_dangerous_deserialization=True)
        return None

    # ----------------------------------------------------------------- write
    def add_documents(self, chunks: list[Document]) -> list[str]:
        ids = [c.metadata["chunk_id"] for c in chunks]
        with self._lock:
            if self.backend == "faiss":
                from langchain_community.vectorstores import FAISS

                if self._store is None:
                    self._store = FAISS.from_documents(chunks, self.embeddings, ids=ids)
                else:
                    self._store.add_documents(chunks, ids=ids)
                self._store.save_local(str(self.s.vector_dir / "faiss"))
            else:
                self._store.add_documents(chunks, ids=ids)
        return ids

    def delete(self, ids: list[str]) -> None:
        if not ids or self._store is None:
            return
        with self._lock:
            self._store.delete(ids=ids)
            if self.backend == "faiss":
                self._store.save_local(str(self.s.vector_dir / "faiss"))

    # ------------------------------------------------------------------ read
    def search(self, query: str, k: int, doc_ids: list[str] | None = None, mmr: bool | None = None) -> list[Document]:
        if self._store is None:
            return []
        mmr = self.s.use_mmr if mmr is None else mmr
        flt = self._filter(doc_ids)
        kwargs = {"k": k}
        if flt is not None:
            kwargs["filter"] = flt
        if mmr:
            # MMR balances relevance and diversity so we don't get 5 near-duplicate chunks.
            return self._store.max_marginal_relevance_search(query, fetch_k=self.s.retrieval_fetch_k, **kwargs)
        return self._store.similarity_search(query, **kwargs)

    def search_with_scores(self, query: str, k: int, doc_ids: list[str] | None = None):
        if self._store is None:
            return []
        flt = self._filter(doc_ids)
        kwargs = {"k": k} | ({"filter": flt} if flt is not None else {})
        return self._store.similarity_search_with_relevance_scores(query, **kwargs)

    def _filter(self, doc_ids: list[str] | None):
        if not doc_ids:
            return None
        if self.backend == "faiss":
            # FAISS (LangChain) accepts a callable filter on metadata.
            allowed = set(doc_ids)
            return lambda md: md.get("doc_id") in allowed
        if len(doc_ids) == 1:
            return {"doc_id": doc_ids[0]}
        return {"doc_id": {"$in": doc_ids}}  # Chroma & Pinecone syntax
