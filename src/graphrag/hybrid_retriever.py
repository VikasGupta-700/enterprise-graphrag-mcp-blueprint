"""Multi-tenant Hybrid Retriever combining BM25 lexical scoring, TF-IDF dense cosine, and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class DocumentChunk:
    doc_id: str
    tenant_id: str
    text: str
    entity_ids: List[str]


@dataclass
class RetrievalHit:
    doc_id: str
    text: str
    rrf_score: float
    entity_ids: List[str]


class MultiTenantHybridRetriever:
    """Tenant-isolated hybrid retriever with BM25 + TF-IDF Cosine + RRF."""

    def __init__(self) -> None:
        self._chunks: List[DocumentChunk] = []

    def add_documents(self, chunks: List[DocumentChunk]) -> None:
        self._chunks.extend(chunks)

    def search(self, tenant_id: str, query: str, top_k: int = 5, rrf_k: int = 60) -> List[RetrievalHit]:
        scoped = [c for c in self._chunks if c.tenant_id == tenant_id]
        if not scoped:
            return []

        q_toks = _tokens(query)
        doc_toks = [_tokens(c.text) for c in scoped]
        n_docs = len(scoped)
        avgdl = sum(len(t) for t in doc_toks) / max(n_docs, 1)

        df: Counter[str] = Counter()
        for toks in doc_toks:
            df.update(set(toks))

        # 1. BM25 ranking
        k1, b = 1.5, 0.75
        bm25_scores: List[tuple[int, float]] = []
        for idx, toks in enumerate(doc_toks):
            tf = Counter(toks)
            score = 0.0
            dl = len(toks)
            for qt in q_toks:
                if qt not in tf:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                num = tf[qt] * (k1 + 1.0)
                den = tf[qt] + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
                score += idf * (num / den)
            bm25_scores.append((idx, score))
        bm25_ranked = [idx for idx, _ in sorted(bm25_scores, key=lambda x: x[1], reverse=True)]

        # 2. TF-IDF cosine ranking
        q_tf = Counter(q_toks)
        cos_scores: List[tuple[int, float]] = []
        for idx, toks in enumerate(doc_toks):
            d_tf = Counter(toks)
            common = set(q_tf.keys()) & set(d_tf.keys())
            dot = sum(
                (q_tf[t] * (math.log((1 + n_docs) / (1 + df[t])) + 1.0))
                * (d_tf[t] * (math.log((1 + n_docs) / (1 + df[t])) + 1.0))
                for t in common
            )
            q_norm = math.sqrt(sum((q_tf[t] * (math.log((1 + n_docs) / (1 + df.get(t, 0))) + 1.0)) ** 2 for t in q_tf))
            d_norm = math.sqrt(sum((d_tf[t] * (math.log((1 + n_docs) / (1 + df[t])) + 1.0)) ** 2 for t in d_tf))
            cos = dot / max(q_norm * d_norm, 1e-9)
            cos_scores.append((idx, cos))
        cos_ranked = [idx for idx, _ in sorted(cos_scores, key=lambda x: x[1], reverse=True)]

        # 3. Reciprocal Rank Fusion
        rrf: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(cos_ranked, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        top_indices = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        return [
            RetrievalHit(
                doc_id=scoped[idx].doc_id,
                text=scoped[idx].text,
                rrf_score=round(rrf[idx], 6),
                entity_ids=scoped[idx].entity_ids,
            )
            for idx in top_indices
        ]
