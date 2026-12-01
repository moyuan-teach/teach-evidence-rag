from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class Document:
    """Immutable knowledge document with version and access-control metadata."""

    id: str
    version: int
    title: str
    text: str
    readers: Tuple[str, ...]
    category: str = "general"

    def is_readable_by(self, user: str) -> bool:
        return "*" in self.readers or user in self.readers


@dataclass(frozen=True)
class Chunk:
    """A traceable slice of a Document retaining provenance offsets."""

    chunk_id: str
    doc_id: str
    doc_version: int
    doc_title: str
    category: str
    readers: Tuple[str, ...]
    chunk_index: int
    start_offset: int
    end_offset: int
    text: str

    @property
    def citation_key(self) -> str:
        return f"{self.doc_id}#{self.chunk_index}"


@dataclass(frozen=True)
class SearchHit:
    """Ranked retrieval result combining BM25, phrase boost, and title boost."""

    chunk: Chunk
    bm25_score: float
    lexical_score: float
    title_boost: float
    combined_score: float
    matched_terms: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Citation:
    """Verified evidence reference attached to an answer claim."""

    citation_key: str
    doc_id: str
    doc_version: int
    doc_title: str
    chunk_index: int
    quote: str
    score: float


@dataclass(frozen=True)
class TraceRecord:
    """Structured observability record emitted for every assistant request."""

    trace_id: str
    user: str
    question: str
    status: str
    total_docs: int
    acl_allowed_docs: int
    acl_filtered_docs: int
    candidate_chunks: int
    returned_citations: int
    top_score: float
    citations_verified: bool
    injection_sanitized: bool
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "user": self.user,
            "question": self.question,
            "status": self.status,
            "total_docs": self.total_docs,
            "acl_allowed_docs": self.acl_allowed_docs,
            "acl_filtered_docs": self.acl_filtered_docs,
            "candidate_chunks": self.candidate_chunks,
            "returned_citations": self.returned_citations,
            "top_score": round(self.top_score, 4),
            "citations_verified": self.citations_verified,
            "injection_sanitized": self.injection_sanitized,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True)
class AnswerResult:
    """Final contract returned by EvidenceRAGAssistant.answer()."""

    status: str
    answer: str
    citations: Tuple[Citation, ...]
    trace: TraceRecord
    refusal_reason: str = ""
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "refusal_reason": self.refusal_reason,
            "warnings": list(self.warnings),
            "citations": [
                {
                    "citation_key": c.citation_key,
                    "doc_id": c.doc_id,
                    "doc_version": c.doc_version,
                    "doc_title": c.doc_title,
                    "chunk_index": c.chunk_index,
                    "quote": c.quote,
                    "score": round(c.score, 4),
                }
                for c in self.citations
            ],
            "trace": self.trace.to_dict(),
        }
