"""Virtual assistant: a tool-calling agent over the document services.

The LLM decides which tools to call (search, QA, summaries, field
extraction, listing) and can chain several calls for multi-step tasks,
e.g. "compare the payment terms in the two vendor contracts".
"""
import json
import logging
import threading
from collections import defaultdict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.config import get_settings
from app.rag.qa import RAGService, format_context
from app.registry import DocumentRegistry

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an enterprise virtual assistant for company documents.\n"
    "- Use tools to look things up; never answer document questions from memory.\n"
    "- For factual questions call `answer_question`, which returns a validated, cited answer.\n"
    "- For comparisons, call tools once per document and then compare.\n"
    "- Keep citations (document name and page) in your final reply.\n"
    "- If tools return nothing relevant, say so plainly."
)


def build_tools(rag: RAGService, registry: DocumentRegistry):
    @tool
    def list_documents() -> str:
        """List all indexed documents with their id, filename, category and status."""
        docs = [
            {"doc_id": r["doc_id"], "filename": r.get("filename"),
             "category": (r.get("classification") or {}).get("category"), "status": r.get("status")}
            for r in registry.list()
        ]
        return json.dumps(docs) if docs else "No documents indexed."

    @tool
    def search_documents(query: str, doc_id: str | None = None, k: int = 5) -> str:
        """Semantic search over document chunks. Optionally restrict to one doc_id. Returns raw passages."""
        docs = rag.retrieve(query, [doc_id] if doc_id else None, k=min(k, 10))
        return format_context(docs) if docs else "No matching passages."

    @tool
    def answer_question(question: str, doc_ids: list[str] | None = None) -> str:
        """Answer a factual question from the documents with citations and hallucination checks."""
        result = rag.answer(question, doc_ids=doc_ids)
        return json.dumps({
            "answer": result["answer"],
            "sources": [f"{c['source']} p.{c['page']}" if c.get("page") else c["source"] for c in result["citations"]],
            "grounding_score": (result["validation"] or {}).get("grounding_score"),
        })

    @tool
    def get_document_summary(doc_id: str) -> str:
        """Get the stored summary and classification for a document."""
        rec = registry.get(doc_id)
        if not rec:
            return f"Document {doc_id} not found."
        return json.dumps({"filename": rec.get("filename"), "classification": rec.get("classification"),
                           "summary": rec.get("summary")})

    @tool
    def get_extracted_fields(doc_id: str) -> str:
        """Get key-value fields (amounts, dates, parties, IDs) extracted from a document."""
        rec = registry.get(doc_id)
        if not rec:
            return f"Document {doc_id} not found."
        return json.dumps({"filename": rec.get("filename"), "fields": rec.get("extracted_fields", [])})

    return [list_documents, search_documents, answer_question, get_document_summary, get_extracted_fields]


class VirtualAssistant:
    def __init__(self, llm: BaseChatModel, rag: RAGService, registry: DocumentRegistry):
        self.s = get_settings()
        self.tools = build_tools(rag, registry)
        self.tool_map = {t.name: t for t in self.tools}
        self.llm = llm.bind_tools(self.tools)
        self._sessions: dict[str, list[BaseMessage]] = defaultdict(list)
        self._lock = threading.Lock()

    def chat(self, session_id: str, message: str) -> dict:
        with self._lock:
            history = list(self._sessions[session_id])

        messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT), *history, HumanMessage(message)]
        trace = []

        for _ in range(self.s.agent_max_iterations):
            ai: AIMessage = self.llm.invoke(messages)
            messages.append(ai)
            if not ai.tool_calls:
                break
            for call in ai.tool_calls:
                tool_fn = self.tool_map.get(call["name"])
                try:
                    output = tool_fn.invoke(call["args"]) if tool_fn else f"Unknown tool {call['name']}"
                except Exception as exc:  # surface tool errors to the model so it can recover
                    log.exception("Tool %s failed", call["name"])
                    output = f"Tool error: {exc}"
                trace.append({"tool": call["name"], "args": call["args"], "output_preview": str(output)[:300]})
                messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        else:
            messages.append(AIMessage("I wasn't able to complete that within the step limit. "
                                      "Could you narrow the request?"))

        reply = messages[-1].content if isinstance(messages[-1], AIMessage) else ""
        with self._lock:
            # Persist only user/assistant turns, not raw tool chatter.
            self._sessions[session_id].extend([HumanMessage(message), AIMessage(reply)])
            self._sessions[session_id] = self._sessions[session_id][-self.s.session_max_messages:]

        return {"session_id": session_id, "reply": reply, "tool_calls": trace}

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
