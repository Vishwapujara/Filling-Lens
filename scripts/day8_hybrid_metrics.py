"""Day 8 (part 2): run hit@k, MRR, and nDCG against the golden set using hybrid
(dense + BM25 via Reciprocal Rank Fusion) retrieval, on the section-aware chunker,
and compare against Day 7's dense-only numbers.

Run: python scripts/day8_hybrid_metrics.py
"""

from collections import defaultdict

from filinglens.evals.golden_set import is_relevant, load_golden_set, resolve_gold_spans
from filinglens.evals.retrieval_metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from filinglens.index.retriever import HybridRetriever

from day7_dense_metrics import is_single_ticker

K_VALUES = [1, 5, 10]


def run(chunker_name: str, top_k: int = 10, candidate_pool: int = 50, verbose: bool = True) -> list[dict]:
    retriever = HybridRetriever(chunker_name)
    questions = load_golden_set()
    answerable = [q for q in questions if q["gold_chunk_ids"]]

    per_query = []
    for q in answerable:
        gold_spans = resolve_gold_spans(q)
        ticker_filter = q["ticker"] if is_single_ticker(q) else None
        retrieved = retriever.search(q["question"], limit=top_k, candidate_pool=candidate_pool, ticker=ticker_filter)
        relevance = [is_relevant(r, gold_spans) for r in retrieved]
        per_query.append({"question": q, "relevance": relevance})

    if verbose:
        print(f"=== {chunker_name} — hybrid (dense + BM25 RRF), {len(answerable)} answerable questions ===")
        for k in K_VALUES:
            hit = mean([hit_at_k(pq["relevance"], k) for pq in per_query])
            ndcg = mean([ndcg_at_k(pq["relevance"], k) for pq in per_query])
            print(f"hit@{k}={hit:.3f}  nDCG@{k}={ndcg:.3f}")
        mrr = mean([reciprocal_rank(pq["relevance"]) for pq in per_query])
        print(f"MRR={mrr:.3f}")

        by_category = defaultdict(list)
        for pq in per_query:
            by_category[pq["question"]["category"]].append(hit_at_k(pq["relevance"], 5))
        print("\nhit@5 by category:")
        for cat, hits in sorted(by_category.items()):
            print(f"  {cat}: {mean(hits):.3f}  (n={len(hits)})")

    return per_query


if __name__ == "__main__":
    run("section_aware")
