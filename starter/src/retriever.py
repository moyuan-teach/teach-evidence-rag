from __future__ import annotations

from typing import List, Sequence, Tuple

from .models import Chunk, SearchHit


def tokenize(text: str) -> List[str]:
    # TODO(chapter-3): 实现中英文混合分词：
    # 1. 保留 ASCII 字母数字词元（小写）；
    # 2. 对中文连续串同时切出二元组（bigram）和单字（unigram）；
    # 3. 过滤高频停用词。
    raise NotImplementedError("Implement tokenize in Chapter 3")


class HybridRetriever:
    """ACL-first BM25 + lexical coverage + title-boost retriever with deduplication."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        dedup_jaccard_threshold: float = 0.85,
    ) -> None:
        self.chunks = tuple(chunks)
        self.k1 = k1
        self.b = b
        self.dedup_jaccard_threshold = dedup_jaccard_threshold
        # TODO(chapter-3): 预计算每个 chunk 的词频、平均长度与全局 IDF 表。

    def search(
        self,
        user: str,
        question: str,
        *,
        top_k: int = 3,
        max_per_doc: int = 1,
    ) -> Tuple[List[SearchHit], int]:
        # TODO(chapter-3):
        # 1. 先按 user 过滤 ACL（严禁先打分再过滤）；
        # 2. 计算平滑饱和 BM25 + 词法覆盖度 + 标题加权得分；
        # 3. 按单文档上限与 Jaccard 相似度去重后返回 (hits, allowed_chunk_count)。
        raise NotImplementedError("Implement HybridRetriever.search in Chapter 3")
