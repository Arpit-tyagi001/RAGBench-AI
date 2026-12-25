import math
from typing import Iterable, List, Optional, Sequence, Set
from app.schemas.metrics import RetrievalMetrics


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for item_id in set(top_k) if item_id in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    if not retrieved_ids or not relevant_ids:
        return 0.0
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0 or not retrieved_ids or not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    dcg = 0.0
    seen: Set[str] = set()
    for rank, item_id in enumerate(top_k, start=1):
        if item_id in relevant_ids and item_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(item_id)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_retrieval(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int = 5,
    should_refuse: bool = False,
) -> Optional[RetrievalMetrics]:
    if should_refuse:
        return None
    relevant_set = set(relevant_ids)
    if not relevant_set:
        return None
    return RetrievalMetrics(
        k=k,
        precision_at_k=round(precision_at_k(retrieved_ids, relevant_set, k), 4),
        recall_at_k=round(recall_at_k(retrieved_ids, relevant_set, k), 4),
        mrr=round(reciprocal_rank(retrieved_ids[:k], relevant_set), 4),
        ndcg_at_k=round(ndcg_at_k(retrieved_ids, relevant_set, k), 4),
    )


def check_refusal_accuracy(refused: bool, should_refuse: bool) -> bool:
    return refused == should_refuse


def check_citation_syntax(
    cited_ids: Sequence[str],
    retrieved_ids: Sequence[str],
    refused: bool = False,
) -> bool:
    if refused:
        return len(cited_ids) == 0
    if not cited_ids:
        return False
    retrieved_set = set(retrieved_ids)
    return all(cid in retrieved_set for cid in cited_ids)