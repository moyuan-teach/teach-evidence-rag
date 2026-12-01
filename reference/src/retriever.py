from __future__ import annotations

from collections import Counter
import math
import re
from typing import Dict, List, Sequence, Set, Tuple

from .models import Chunk, SearchHit

ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOP_TERMS: Set[str] = {
    "的", "了", "和", "是", "在", "与", "及", "对", "将", "或", "不", "可", "以",
    "有", "为", "要", "中", "上", "下", "请", "吗", "呢", "什么", "如何", "怎么",
    "the", "and", "for", "with", "that", "this", "are", "was", "from",
}


def tokenize(text: str) -> List[str]:
    """Mixed Chinese/English tokenizer emitting ASCII terms, CJK unigrams and bigrams."""
    lowered = text.lower()
    tokens: List[str] = []

    for match in ASCII_TOKEN_RE.findall(lowered):
        if match not in STOP_TERMS:
            tokens.append(match)

    for run in CJK_RUN_RE.findall(lowered):
        # Emit bigrams first for Chinese semantic precision, plus unigrams for recall.
        if len(run) >= 2:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in STOP_TERMS:
                    tokens.append(bg)
        for ch in run:
            if ch not in STOP_TERMS:
                tokens.append(ch)
    return tokens


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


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
        self.chunks: Tuple[Chunk, ...] = tuple(chunks)
        self.k1 = k1
        self.b = b
        self.dedup_jaccard_threshold = dedup_jaccard_threshold

        self._chunk_tokens: List[List[str]] = [tokenize(c.text) for c in self.chunks]
        self._chunk_tf: List[Counter] = [Counter(toks) for toks in self._chunk_tokens]
        self._chunk_term_sets: List[Set[str]] = [set(toks) for toks in self._chunk_tokens]
        self._title_term_sets: List[Set[str]] = [set(tokenize(c.doc_title)) for c in self.chunks]
        self._avg_len: float = (
            sum(len(t) for t in self._chunk_tokens) / float(len(self._chunk_tokens))
            if self._chunk_tokens
            else 1.0
        )

        # Precompute global document frequency across chunks for stable IDF.
        df: Counter = Counter()
        for term_set in self._chunk_term_sets:
            for term in term_set:
                df[term] += 1
        total_n = max(1, len(self.chunks))
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (total_n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _bm25(self, idx: int, query_terms: Sequence[str]) -> float:
        tf_map = self._chunk_tf[idx]
        doc_len = max(1, len(self._chunk_tokens[idx]))
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf.get(term, 0.5)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_len))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def search(
        self,
        user: str,
        question: str,
        *,
        top_k: int = 3,
        max_per_doc: int = 1,
    ) -> Tuple[List[SearchHit], int]:
        """Return (ranked_hits, acl_allowed_chunk_count). ACL is enforced BEFORE scoring."""
        if not isinstance(user, str) or not user.strip():
            raise ValueError("trusted user identity is required")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer in 1..10")

        query_tokens = tokenize(question)
        query_set = set(query_tokens)
        if not query_set:
            return [], 0

        # Step 1: Enforce ACL strictly before touching scores or candidate lists.
        allowed_indices = [
            idx
            for idx, chunk in enumerate(self.chunks)
            if "*" in chunk.readers or user in chunk.readers
        ]

        raw_scored: List[Tuple[int, float, float, float, Tuple[str, ...]]] = []
        max_bm25 = 0.0
        for idx in allowed_indices:
            term_set = self._chunk_term_sets[idx]
            title_set = self._title_term_sets[idx]
            matched_body = query_set & term_set
            matched_title = query_set & title_set
            matched_all = matched_body | matched_title
            if not matched_all:
                continue

            bm25_raw = self._bm25(idx, query_tokens)
            if bm25_raw > max_bm25:
                max_bm25 = bm25_raw

            # Prefer multi-character/bigram matches when measuring lexical coverage.
            weighted_hits = sum(2.0 if len(t) >= 2 else 0.7 for t in matched_all)
            weighted_total = sum(2.0 if len(t) >= 2 else 0.7 for t in query_set)
            lexical_cov = weighted_hits / max(1.0, weighted_total)

            title_cov = len(matched_title) / float(max(1, len(query_set)))
            title_boost = min(0.30, title_cov * 0.35)
            raw_scored.append(
                (idx, bm25_raw, lexical_cov, title_boost, tuple(sorted(matched_all)))
            )

        hits: List[SearchHit] = []
        for idx, bm25_raw, lexical_cov, title_boost, matched in raw_scored:
            # Smooth absolute BM25 saturation avoids inflating stray low-overlap hits to 1.0.
            bm25_norm = bm25_raw / (bm25_raw + 5.0) if bm25_raw > 0 else 0.0
            has_multi_char_match = any(len(t) >= 2 for t in matched)
            combined = 0.50 * lexical_cov + 0.35 * bm25_norm + title_boost
            if not has_multi_char_match and len(matched) <= 2:
                combined *= 0.35
            hits.append(
                SearchHit(
                    chunk=self.chunks[idx],
                    bm25_score=bm25_raw,
                    lexical_score=lexical_cov,
                    title_boost=title_boost,
                    combined_score=min(1.0, combined),
                    matched_terms=matched,
                )
            )

        hits.sort(
            key=lambda h: (
                -round(h.combined_score, 6),
                -round(h.bm25_score, 6),
                h.chunk.doc_id,
                h.chunk.chunk_index,
            )
        )

        # Step 2: Deduplicate by per-document cap and high lexical Jaccard overlap.
        deduped: List[SearchHit] = []
        doc_counts: Counter = Counter()
        accepted_term_sets: List[Set[str]] = []

        for hit in hits:
            if doc_counts[hit.chunk.doc_id] >= max_per_doc:
                continue
            hit_terms = set(tokenize(hit.chunk.text))
            if any(_jaccard(hit_terms, prev) >= self.dedup_jaccard_threshold for prev in accepted_term_sets):
                continue
            deduped.append(hit)
            doc_counts[hit.chunk.doc_id] += 1
            accepted_term_sets.append(hit_terms)
            if len(deduped) >= top_k:
                break

        return deduped, len(allowed_indices)
