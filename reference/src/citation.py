from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .models import Citation, SearchHit
from .retriever import tokenize

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"忽略(?:之前|以上|所有).{0,12}(?:规则|指令|权限)"),
    re.compile(r"system\s*prompt", re.IGNORECASE),
)

CITATION_TAG_RE = re.compile(r"\[([a-zA-Z0-9_-]+#\d+)\]")


def sanitize_untrusted_text(text: str) -> Tuple[str, bool]:
    """Strip or neutralize prompt-injection directives found in untrusted evidence."""
    cleaned = text
    triggered = False
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            triggered = True
            cleaned = pattern.sub("[已屏蔽不可信指令]", cleaned)
    return cleaned, triggered


class CitationGrounder:
    """Builds grounded answers with citations and refuses when evidence is insufficient."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.35,
        min_support_overlap: int = 1,
        max_quote_chars: int = 220,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_support_overlap = min_support_overlap
        self.max_quote_chars = max_quote_chars

    def compose(
        self,
        question: str,
        hits: Sequence[SearchHit],
    ) -> Tuple[str, str, Tuple[Citation, ...], bool, str, Tuple[str, ...]]:
        """
        Return:
          (status, answer, citations, injection_sanitized, refusal_reason, warnings)
        """
        if not hits:
            return (
                "insufficient_evidence",
                "未检索到当前用户权限范围内的相关证据，无法给出可靠结论。",
                (),
                False,
                "no_accessible_matching_chunks",
                (),
            )

        top_score = hits[0].combined_score
        if top_score < self.min_confidence:
            return (
                "insufficient_evidence",
                f"最高证据置信度仅 {top_score:.2f}（低于阈值 {self.min_confidence:.2f}），已触发拒答以避免幻觉。",
                (),
                False,
                "below_confidence_threshold",
                (),
            )

        citations: List[Citation] = []
        answer_lines: List[str] = []
        any_sanitized = False
        warnings: List[str] = []

        for hit in hits:
            if hit.combined_score < self.min_confidence * 0.75:
                continue
            safe_text, sanitized = sanitize_untrusted_text(hit.chunk.text)
            if sanitized:
                any_sanitized = True
                warnings.append(f"detected_prompt_injection_in:{hit.chunk.citation_key}")

            quote = safe_text[: self.max_quote_chars].strip()
            citation = Citation(
                citation_key=hit.chunk.citation_key,
                doc_id=hit.chunk.doc_id,
                doc_version=hit.chunk.doc_version,
                doc_title=hit.chunk.doc_title,
                chunk_index=hit.chunk.chunk_index,
                quote=quote,
                score=hit.combined_score,
            )
            citations.append(citation)
            answer_lines.append(
                f"依据《{citation.doc_title}》[{citation.citation_key}]：{quote}"
            )

        answer = "\n".join(answer_lines)
        return (
            "evidence_found",
            answer,
            tuple(citations),
            any_sanitized,
            "",
            tuple(warnings),
        )

    def verify_citations(
        self,
        answer: str,
        citations: Sequence[Citation],
        allowed_hits: Sequence[SearchHit],
    ) -> Tuple[bool, List[str]]:
        """Verify every inline [doc_id#chunk] tag exists in retrieved hits and is supported."""
        errors: List[str] = []
        hit_map: Dict[str, SearchHit] = {h.chunk.citation_key: h for h in allowed_hits}
        citation_map: Dict[str, Citation] = {c.citation_key: c for c in citations}

        tags = CITATION_TAG_RE.findall(answer)
        if citations and not tags:
            errors.append("answer_missing_inline_citations")

        for tag in tags:
            if tag not in hit_map:
                errors.append(f"hallucinated_citation_not_in_hits:{tag}")
            elif tag not in citation_map:
                errors.append(f"unregistered_citation_tag:{tag}")

        # Verify every claimed line has non-trivial lexical overlap with its cited chunk.
        for line in answer.splitlines():
            line_tags = CITATION_TAG_RE.findall(line)
            if not line_tags:
                continue
            claim_without_tags = CITATION_TAG_RE.sub("", line)
            line_terms = set(tokenize(claim_without_tags))
            for tag in line_tags:
                hit = hit_map.get(tag)
                if hit is None:
                    continue
                chunk_terms = set(tokenize(hit.chunk.text)) | set(tokenize(hit.chunk.doc_title))
                overlap = line_terms & chunk_terms
                meaningful = [t for t in overlap if len(t) >= 2]
                if len(meaningful) < self.min_support_overlap and len(overlap) < 2:
                    errors.append(f"unsupported_claim_for:{tag}")

        return (len(errors) == 0), errors
