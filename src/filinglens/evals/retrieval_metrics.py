"""hit@k, MRR, and nDCG, implemented from scratch (no ir_measures / pytrec_eval) so we
can explain exactly how each one works rather than just cite a library's docstring.
Relevance is binary here (a chunk either overlaps a gold span or it doesn't).
"""

import math


def hit_at_k(relevance: list[bool], k: int) -> float:
    """1.0 if at least one relevant item appears in the top k, else 0.0."""
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: list[bool]) -> float:
    """1 / (rank of the first relevant item, 1-indexed); 0.0 if none are relevant.
    Averaging this over queries gives MRR."""
    for i, rel in enumerate(relevance):
        if rel:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(relevance: list[bool], k: int) -> float:
    """Discounted cumulative gain: each relevant item contributes 1, discounted by
    1/log2(rank+1) — a relevant item at rank 1 contributes more than one at rank 10."""
    total = 0.0
    for i, rel in enumerate(relevance[:k]):
        if rel:
            rank = i + 1
            total += 1.0 / math.log2(rank + 1)
    return total


def ndcg_at_k(relevance: list[bool], k: int) -> float:
    """DCG normalized by the best possible DCG (all relevant items ranked first),
    so a perfect ranking always scores 1.0 regardless of how many relevant items exist."""
    num_relevant = sum(relevance)
    ideal = [True] * min(num_relevant, k) + [False] * max(0, k - num_relevant)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(relevance, k) / idcg


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
