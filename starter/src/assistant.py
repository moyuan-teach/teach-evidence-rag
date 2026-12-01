from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .chunker import DocumentChunker
from .citation import CitationGrounder
from .models import AnswerResult, Chunk, Document, TraceRecord
from .retriever import HybridRetriever


def load_corpus(path: Path) -> List[Document]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("corpus JSON must be a list of documents")
    return [
        Document(
            id=item["id"],
            version=item["version"],
            title=item["title"],
            text=item["text"],
            readers=tuple(item["readers"]),
            category=item.get("category", "general"),
        )
        for item in records
    ]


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
        # TODO(chapter-5): 校验文档 ID 唯一性、版本号与非空正文，
        # 重新分块并构建新检索器，最后原子替换 self.documents / self.chunks / self.retriever。
        raise NotImplementedError("Implement EvidenceRAGAssistant.replace in Chapter 5")

    def answer(
        self,
        user: str,
        question: str,
        *,
        top_k: int = 3,
        max_per_doc: int = 1,
    ) -> AnswerResult:
        # TODO(chapter-5): 校验输入参数，串联 retriever -> grounder -> verify_citations，
        # 在引用校验失败时自动降级为拒答，并记录完整 TraceRecord 到 self.traces。
        raise NotImplementedError("Implement EvidenceRAGAssistant.answer in Chapter 5")
