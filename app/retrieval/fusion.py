from functools import partial
from typing import Callable

Hits = list[tuple[int, float]]            # [(chunk_id, score), ...] best first
FusionFn = Callable[[list[Hits]], Hits]


def reciprocal_rank_fusion(ranked_lists: list[Hits], k_const: int = 60) -> Hits:
    fused: dict[int, float] = {}
    for hits in ranked_lists:
        for rank, (chunk_id, _score) in enumerate(hits, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k_const + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def weighted_fusion(ranked_lists: list[Hits], weights: list[float] | None = None) -> Hits:
    weights = weights or [1.0] * len(ranked_lists)
    fused: dict[int, float] = {}
    for hits, weight in zip(ranked_lists, weights):
        if not hits:
            continue
        values = [s for _, s in hits]
        lo, hi = min(values), max(values)
        for chunk_id, score in hits:
            norm = 1.0 if hi == lo else (score - lo) / (hi - lo)   # min-max to 0..1
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight * norm
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def get_fusion(name: str, rrf_k: int = 60) -> FusionFn:
    if name == "rrf":
        return partial(reciprocal_rank_fusion, k_const=rrf_k)
    if name == "weighted":
        return weighted_fusion
    raise ValueError(f"Unknown fusion strategy: {name!r} (use 'rrf' or 'weighted')")