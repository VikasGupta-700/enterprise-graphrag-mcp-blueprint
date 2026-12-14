"""Retrieval evaluation metrics (Precision@K, Recall@K, MRR) for Hybrid GraphRAG."""

from __future__ import annotations

from typing import Iterable, Sequence, Set


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Compute Precision@K over the top-k retrieved document IDs."""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return round(hits / len(top_k), 4)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Compute Recall@K over the top-k retrieved document IDs."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def mean_reciprocal_rank(queries_results: Iterable[tuple[Sequence[str], Set[str]]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across multiple (retrieved_ids, relevant_ids) pairs."""
    rr_sum = 0.0
    count = 0
    for retrieved_ids, relevant_ids in queries_results:
        count += 1
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                rr_sum += 1.0 / rank
                break
    return round(rr_sum / count, 4) if count > 0 else 0.0
