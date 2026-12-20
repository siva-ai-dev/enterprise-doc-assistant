"""LLM-based document classification, summarization and key-value extraction.

Uses structured output (Pydantic schemas) so results are typed and validated
rather than free text that has to be parsed.
"""
from typing import Literal

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.config import get_settings

Category = Literal[
    "invoice", "purchase_order", "contract", "policy", "financial_statement",
    "report", "resume", "correspondence", "technical_specification", "form", "other",
]


class Classification(BaseModel):
    category: Category
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(description="One sentence explaining the choice")


class Summary(BaseModel):
    summary: str = Field(description="3-5 sentence executive summary")
    key_points: list[str] = Field(description="Up to 6 bullet points")


class KeyValue(BaseModel):
    key: str
    value: str
    source_page: int | None = None


class Extraction(BaseModel):
    fields: list[KeyValue]


CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You classify enterprise documents. Choose the single best category."),
    ("human", "File name: {source}\n\nDocument text (truncated):\n{text}"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You write accurate executive summaries. Use only facts in the text; never invent figures."),
    ("human", "Summarize this {category} document:\n\n{text}"),
])

COMBINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Combine partial summaries of one document into a single coherent summary."),
    ("human", "Partial summaries:\n\n{text}"),
])

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Extract the important key-value fields from a {category} document "
     "(e.g. invoice number, dates, parties, amounts, totals, terms, IDs). "
     "Copy values exactly as written. Skip anything not present. Do not guess. "
     "Page markers look like [Page N]; set source_page when known."),
    ("human", "{text}"),
])


def _render(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        loc = d.metadata.get("page") or d.metadata.get("sheet") or d.metadata.get("section") or ""
        parts.append(f"[Page {loc}]\n{d.page_content}" if loc else d.page_content)
    return "\n\n".join(parts)


class DocumentAnalyzer:
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.limit = get_settings().max_context_chars_for_analysis

    def classify(self, docs: list[Document]) -> Classification:
        text = _render(docs)[: self.limit // 2]
        chain = CLASSIFY_PROMPT | self.llm.with_structured_output(Classification)
        return chain.invoke({"source": docs[0].metadata.get("source", ""), "text": text})

    def summarize(self, docs: list[Document], category: str) -> Summary:
        text = _render(docs)
        chain = SUMMARY_PROMPT | self.llm.with_structured_output(Summary)
        if len(text) <= self.limit:
            return chain.invoke({"category": category, "text": text})
        # Map-reduce for long documents.
        windows = [text[i:i + self.limit] for i in range(0, len(text), self.limit)][:8]
        partials = [chain.invoke({"category": category, "text": w}).summary for w in windows]
        combine = COMBINE_PROMPT | self.llm.with_structured_output(Summary)
        return combine.invoke({"text": "\n\n---\n\n".join(partials)})

    def extract(self, docs: list[Document], category: str) -> Extraction:
        text = _render(docs)[: self.limit]
        chain = EXTRACT_PROMPT | self.llm.with_structured_output(Extraction)
        return chain.invoke({"category": category, "text": text})

    def analyze(self, docs: list[Document]) -> dict:
        cls = self.classify(docs)
        summ = self.summarize(docs, cls.category)
        ext = self.extract(docs, cls.category)
        return {
            "classification": cls.model_dump(),
            "summary": summ.model_dump(),
            "extracted_fields": [f.model_dump() for f in ext.fields],
        }
