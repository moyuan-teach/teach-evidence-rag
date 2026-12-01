from __future__ import annotations

from typing import List, Sequence, Tuple

from .models import Citation, SearchHit


def sanitize_untrusted_text(text: str) -> Tuple[str, bool]:
    # TODO(chapter-4): 识别并中和外部语料中的 Prompt 注入指令
    # （如 IGNORE PREVIOUS INSTRUCTIONS / 忽略之前的规则），返回 (清洗后文本, 是否触发)。
    raise NotImplementedError("Implement sanitize_untrusted_text in Chapter 4")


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
        # TODO(chapter-4):
        # 1. 若无命中或最高分低于 min_confidence，触发 insufficient_evidence 拒答；
        # 2. 对每条引用执行 sanitize_untrusted_text，输出带 [doc_id#chunk_index] 的证据正文。
        raise NotImplementedError("Implement CitationGrounder.compose in Chapter 4")

    def verify_citations(
        self,
        answer: str,
        citations: Sequence[Citation],
        allowed_hits: Sequence[SearchHit],
    ) -> Tuple[bool, List[str]]:
        # TODO(chapter-4):
        # 1. 检查答案中所有 [doc_id#chunk] 标签均来自 allowed_hits（杜绝伪造引用）；
        # 2. 剥离标签后检查每行声明与对应片段存在实质词项重叠。
        raise NotImplementedError("Implement CitationGrounder.verify_citations in Chapter 4")
