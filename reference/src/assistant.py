from __future__ import annotations

import json
from pathlib import Path
import time
import uuid
from typing import Iterable, List, Optional, Sequence, Tuple

from .chunker import DocumentChunker
from .citation import CitationGrounder
from .models import AnswerResult, Chunk, Document, TraceRecord
from .retriever import HybridRetriever


def load_corpus(path: Path) -> List[Document]:
    """Load and validate a JSON corpus file into immutable Document records."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("corpus JSON must be a list of documents")
    docs: List[Document] = []
    for item in records:
        docs.append(
            Document(
                id=item["id"],
                version=item["version"],
                title=item["title"],
                text=item["text"],
                readers=tuple(item["readers"]),
                category=item.get("category", "general"),
            )
        )
    return docs


class EvidenceRAGAssistant:
    """End-to-end Evidence-First RAG pipeline with atomic snapshot replace & tracing."""

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        chunker: Optional[DocumentChunker] = None,
        grounder: Optional[CitationGrounder] = None,
    ) -> None:
        self.chunker = chunker or DocumentChunker(max_chars=160, overlap=32)
        self.grounder = grounder or CitationGrounder(min_confidence=0.35)
        self.documents: Tuple[Document, ...] = ()
        self.chunks: Tuple[Chunk, ...] = ()
        self.retriever: HybridRetriever = HybridRetriever(())
        self.traces: List[TraceRecord] = []
        self.replace(documents)

    def replace(self, documents: Iterable[Document]) -> None:
        """Atomically rebuild the document snapshot and index; deleted docs vanish cleanly."""
        next_docs: List[Document] = []
        seen_ids = set()
        for doc in documents:
            if not isinstance(doc, Document) or not doc.id or doc.id in seen_ids:
                raise ValueError(f"duplicate or invalid document: {getattr(doc, 'id', None)!r}")
            if type(doc.version) is not int or doc.version < 1:
                raise ValueError(f"invalid version for document {doc.id!r}")
            if not isinstance(doc.text, str) or not doc.text.strip():
                raise ValueError(f"empty text for document {doc.id!r}")
            if not doc.readers:
                raise ValueError(f"document {doc.id!r} must declare explicit readers")
            seen_ids.add(doc.id)
            next_docs.append(doc)

        next_chunks = tuple(self.chunker.chunk_corpus(next_docs))
        next_retriever = HybridRetriever(next_chunks)

        # Atomic swap so concurrent/subsequent queries never see stale deleted docs.
        self.documents = tuple(next_docs)
        self.chunks = next_chunks
        self.retriever = next_retriever

    def answer(
        self,
        user: str,
        question: str,
        *,
        top_k: int = 3,
        max_per_doc: int = 1,
    ) -> AnswerResult:
        if not isinstance(user, str) or not user.strip():
            raise ValueError("trusted user identity is required")
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 300:
            raise ValueError("question must contain 1..300 characters")
        if type(top_k) is not int or not 1 <= top_k <= 5:
            raise ValueError("top_k must be an integer in 1..5")

        started = time.perf_counter()
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"

        acl_allowed_docs = sum(1 for d in self.documents if d.is_readable_by(user))
        acl_filtered_docs = len(self.documents) - acl_allowed_docs

        hits, candidate_chunks = self.retriever.search(
            user,
            question,
            top_k=top_k,
            max_per_doc=max_per_doc,
        )

        status, answer_text, citations, sanitized, refusal_reason, warnings = self.grounder.compose(
            question,
            hits,
        )

        verified, verify_errors = self.grounder.verify_citations(answer_text, citations, hits)
        if status == "evidence_found" and not verified:
            status = "insufficient_evidence"
            refusal_reason = "citation_verification_failed:" + ",".join(verify_errors)
            answer_text = "生成结果未能通过引用核验门禁，已自动降级拒答。"
            citations = ()

        latency_ms = (time.perf_counter() - started) * 1000.0
        trace = TraceRecord(
            trace_id=trace_id,
            user=user,
            question=question.strip(),
            status=status,
            total_docs=len(self.documents),
            acl_allowed_docs=acl_allowed_docs,
            acl_filtered_docs=acl_filtered_docs,
            candidate_chunks=candidate_chunks,
            returned_citations=len(citations),
            top_score=hits[0].combined_score if hits else 0.0,
            citations_verified=verified,
            injection_sanitized=sanitized,
            latency_ms=latency_ms,
        )
        self.traces.append(trace)

        return AnswerResult(
            status=status,
            answer=answer_text,
            citations=citations,
            trace=trace,
            refusal_reason=refusal_reason,
            warnings=warnings,
        )
