"""Retrieval-augmented question answering with citations and validation."""
import logging

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.config import get_settings
from app.rag.validation import NOT_FOUND, ResponseValidator
from app.vectorstore.store import VectorStoreManager

log = logging.getLogger(__name__)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an enterprise document assistant. Answer ONLY using the numbered context passages.\n"
     "Rules:\n"
     "- Cite every factual sentence with the passage number in brackets, e.g. [1] or [2][3].\n"
     "- Quote numbers, dates and names exactly as they appear.\n"
     f"- If the context does not contain the answer, reply exactly: \"{NOT_FOUND}\"\n"
     "- Be concise and use bullet points for lists."),
    ("human", "Context passages:\n{context}\n\nQuestion: {question}"),
])

# Retrieval strategy: rewrite follow-ups ("what about the second one?") into
# standalone queries so the vector search has enough signal.
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's latest question as a standalone search query using the chat history. "
               "Return only the rewritten question."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

STRICT_RETRY_NOTE = (
    "\n\nIMPORTANT: Your previous draft included claims not supported by the context. "
    "Only state facts that appear verbatim or directly in the passages, with citations."
)


def format_context(docs: list[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        md = d.metadata
        loc = []
        if "page" in md:
            loc.append(f"page {md['page']}")
        if "sheet" in md:
            loc.append(f"sheet {md['sheet']} rows {md.get('row_start')}-{md.get('row_end')}")
        if "section" in md:
            loc.append(f"section '{md['section']}'")
        header = f"[{i}] {md.get('source', 'unknown')}" + (f" ({', '.join(loc)})" if loc else "")
        blocks.append(f"{header}\n{d.page_content}")
    return "\n\n".join(blocks)


def to_citation(i: int, d: Document) -> dict:
    md = d.metadata
    return {
        "index": i,
        "doc_id": md.get("doc_id"),
        "source": md.get("source"),
        "page": md.get("page"),
        "sheet": md.get("sheet"),
        "section": md.get("section"),
        "snippet": d.page_content[:300],
    }


class RAGService:
    def __init__(self, store: VectorStoreManager, llm: BaseChatModel, validator: ResponseValidator):
        self.s = get_settings()
        self.store = store
        self.llm = llm
        self.validator = validator
        self.answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
        self.condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()

    def condense(self, question: str, history: list[BaseMessage] | None) -> str:
        if not history:
            return question
        return self.condense_chain.invoke({"question": question, "history": history[-6:]}).strip()

    def retrieve(self, query: str, doc_ids: list[str] | None = None, k: int | None = None) -> list[Document]:
        return self.store.search(query, k=k or self.s.retrieval_k, doc_ids=doc_ids)

    def answer(self, question: str, doc_ids: list[str] | None = None,
               history: list[BaseMessage] | None = None, validate: bool = True) -> dict:
        query = self.condense(question, history)
        docs = self.retrieve(query, doc_ids)
        if not docs:
            return {"answer": NOT_FOUND, "standalone_question": query, "citations": [], "validation": None}

        context = format_context(docs)
        answer = self.answer_chain.invoke({"context": context, "question": query})
        validation = None

        if validate:
            validation = self.validator.validate(query, answer, context, docs)
            if not validation.passed:
                log.info("Validation failed (%s); retrying with stricter prompt", validation.reason)
                answer = self.answer_chain.invoke({"context": context, "question": query + STRICT_RETRY_NOTE})
                validation = self.validator.validate(query, answer, context, docs)
                if not validation.passed:
                    answer = (f"{NOT_FOUND} The closest passages are listed in the citations; "
                              "please review them directly.")

        cited = set(validation.cited_indices) if validation else set()
        citations = [to_citation(i, d) for i, d in enumerate(docs, 1) if not cited or i in cited]
        return {
            "answer": answer,
            "standalone_question": query,
            "citations": citations,
            "validation": validation.model_dump() if validation else None,
        }


def history_from_pairs(pairs: list[tuple[str, str]]) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    for role, text in pairs:
        msgs.append(HumanMessage(text) if role == "user" else AIMessage(text))
    return msgs
