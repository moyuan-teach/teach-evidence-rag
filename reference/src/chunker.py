from __future__ import annotations

import re
from typing import List, Sequence, Tuple

from .models import Chunk, Document

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])")


def _split_paragraphs_with_offsets(text: str) -> List[Tuple[int, int, str]]:
    """Split text into non-empty paragraphs while preserving exact char offsets."""
    results: List[Tuple[int, int, str]] = []
    pos = 0
    length = len(text)
    while pos < length:
        next_break = text.find("\n\n", pos)
        end = length if next_break == -1 else next_break
        raw = text[pos:end]
        stripped = raw.strip()
        if stripped:
            lead = raw.find(stripped)
            start_offset = pos + lead
            end_offset = start_offset + len(stripped)
            results.append((start_offset, end_offset, stripped))
        if next_break == -1:
            break
        pos = next_break + 2
    return results


def _window_slice(
    text: str,
    base_offset: int,
    max_chars: int,
    overlap: int,
) -> List[Tuple[int, int, str]]:
    """Slice a long paragraph with sentence preference and deterministic overlap."""
    if len(text) <= max_chars:
        return [(base_offset, base_offset + len(text), text)]

    slices: List[Tuple[int, int, str]] = []
    cursor = 0
    total = len(text)
    step_floor = max(1, max_chars - overlap)

    while cursor < total:
        hard_end = min(total, cursor + max_chars)
        cut_end = hard_end
        if hard_end < total:
            # Prefer snapping back to the last sentence delimiter in the second half.
            window = text[cursor:hard_end]
            boundaries = [m.end() for m in SENTENCE_SPLIT_RE.finditer(window) if m.end() > 0]
            good_boundaries = [b for b in boundaries if b >= max_chars // 2]
            if good_boundaries:
                cut_end = cursor + good_boundaries[-1]

        segment = text[cursor:cut_end].strip()
        if segment:
            rel_lead = text[cursor:cut_end].find(segment)
            seg_start = base_offset + cursor + max(0, rel_lead)
            seg_end = seg_start + len(segment)
            slices.append((seg_start, seg_end, segment))

        if cut_end >= total:
            break
        next_cursor = max(cursor + 1, cut_end - overlap)
        if next_cursor <= cursor:
            next_cursor = cursor + step_floor
        cursor = next_cursor

    return slices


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
        if not doc.text.strip():
            raise ValueError(f"document {doc.id!r} has empty text")

        paragraphs = _split_paragraphs_with_offsets(doc.text)
        raw_spans: List[Tuple[int, int, str]] = []
        for start, _end, para_text in paragraphs:
            raw_spans.extend(
                _window_slice(
                    para_text,
                    base_offset=start,
                    max_chars=self.max_chars,
                    overlap=self.overlap,
                )
            )

        chunks: List[Chunk] = []
        for idx, (start_off, end_off, chunk_text) in enumerate(raw_spans):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.id}:v{doc.version}:c{idx}",
                    doc_id=doc.id,
                    doc_version=doc.version,
                    doc_title=doc.title,
                    category=doc.category,
                    readers=doc.readers,
                    chunk_index=idx,
                    start_offset=start_off,
                    end_offset=end_off,
                    text=chunk_text,
                )
            )
        return chunks

    def chunk_corpus(self, documents: Sequence[Document]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks
