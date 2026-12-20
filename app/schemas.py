"""Request/response models for the REST API."""
from pydantic import BaseModel, Field


class QARequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    doc_ids: list[str] | None = None
    history: list[tuple[str, str]] | None = Field(
        default=None, description='Prior turns as [["user","..."],["assistant","..."]]'
    )
    validate_answer: bool = True


class Citation(BaseModel):
    index: int
    doc_id: str | None
    source: str | None
    page: int | None = None
    sheet: str | None = None
    section: str | None = None
    snippet: str


class QAResponse(BaseModel):
    answer: str
    standalone_question: str
    citations: list[Citation]
    validation: dict | None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls: list[dict]


class SearchRequest(BaseModel):
    query: str
    doc_ids: list[str] | None = None
    k: int = Field(default=5, ge=1, le=20)
