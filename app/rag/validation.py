"""Response validation to reduce hallucinations.

Two layers:
1. Deterministic: citations must exist and point to real context passages.
2. LLM judge: is every claim in the answer supported by the retrieved context?
"""
import re

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

NOT_FOUND = "I couldn't find this information in the available documents."

CITATION_RE = re.compile(r"\[(\d+)\]")


class GroundingVerdict(BaseModel):
    grounded: bool = Field(description="True if every factual claim is supported by the context")
    score: float = Field(ge=0, le=1, description="Fraction of claims supported")
    unsupported_claims: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    passed: bool
    grounding_score: float
    citation_ok: bool
    cited_indices: list[int]
    unsupported_claims: list[str] = []
    reason: str = ""


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict fact-checker. Compare the ANSWER to the CONTEXT. "
     "A claim is supported only if the context states it or it follows directly. "
     "Refusals like 'not found in the documents' count as grounded."),
    ("human", "QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"),
])


def check_citations(answer: str, num_passages: int) -> tuple[bool, list[int]]:
    cited = sorted({int(n) for n in CITATION_RE.findall(answer)})
    if answer.strip().startswith(NOT_FOUND[:20]):
        return True, []
    valid = bool(cited) and all(1 <= n <= num_passages for n in cited)
    return valid, cited


class ResponseValidator:
    def __init__(self, llm: BaseChatModel, min_score: float):
        self.judge = JUDGE_PROMPT | llm.with_structured_output(GroundingVerdict)
        self.min_score = min_score

    def validate(self, question: str, answer: str, context: str, passages: list[Document]) -> ValidationResult:
        citation_ok, cited = check_citations(answer, len(passages))
        verdict = self.judge.invoke({"question": question, "context": context, "answer": answer})
        passed = verdict.grounded and verdict.score >= self.min_score and citation_ok
        reason = "" if passed else (
            "missing/invalid citations" if not citation_ok else "answer contains unsupported claims"
        )
        return ValidationResult(
            passed=passed, grounding_score=verdict.score, citation_ok=citation_ok,
            cited_indices=cited, unsupported_claims=verdict.unsupported_claims, reason=reason,
        )
