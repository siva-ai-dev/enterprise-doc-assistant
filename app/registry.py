"""Tiny JSON-backed document registry (swap for Postgres in production)."""
import json
import threading
from datetime import UTC, datetime
from pathlib import Path


class DocumentRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, default=str))
        tmp.replace(self.path)  # atomic write

    def upsert(self, doc_id: str, **fields) -> dict:
        with self._lock:
            rec = self._data.setdefault(doc_id, {"doc_id": doc_id, "created_at": datetime.now(UTC).isoformat()})
            rec.update(fields)
            rec["updated_at"] = datetime.now(UTC).isoformat()
            self._save()
            return dict(rec)

    def get(self, doc_id: str) -> dict | None:
        rec = self._data.get(doc_id)
        return dict(rec) if rec else None

    def find_by_hash(self, file_hash: str) -> dict | None:
        return next((dict(r) for r in self._data.values() if r.get("file_hash") == file_hash), None)

    def list(self) -> list[dict]:
        return [dict(r) for r in self._data.values()]

    def delete(self, doc_id: str) -> dict | None:
        with self._lock:
            rec = self._data.pop(doc_id, None)
            self._save()
            return rec
