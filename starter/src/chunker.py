from __future__ import annotations

from typing import List, Sequence

from .models import Chunk, Document


class DocumentChunker:
    """Structure-aware sliding-window chunker with full provenance retention."""

    def __init__(self, max_chars: int = 160, overlap: int = 32) -> None:
        if type(max_chars) is not int or max_chars < 40:
            raise ValueError("max_chars must be an integer >= 40")
        if type(overlap) is not int or overlap < 0 or overlap >= max_chars:
            raise ValueError("overlap must be an integer in [0, max_chars)")
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk_document(self, doc: Document) -> List[Chunk]:
        # TODO(chapter-2): 按段落边界与句子优先滑动窗口切分 doc.text，
        # 并确保每个 Chunk 满足 doc.text[start_offset:end_offset] == chunk.text
        # 且保留 doc_id / doc_version / readers / chunk_index 等来源元数据。
        raise NotImplementedError("Implement DocumentChunker.chunk_document in Chapter 2")

    def chunk_corpus(self, documents: Sequence[Document]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
