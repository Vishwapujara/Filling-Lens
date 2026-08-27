"""Day 9: add the bge-reranker-base cross-encoder on top of hybrid search and measure
MRR before vs. after. Flow: hybrid search returns top-50 candidates -> reranker scores
all 50 -> keep top-5.

Run: python scripts/day9_reranker_check.py
"""

from filinglens.evals.golden_set import is_relevant, load_golden_set, resolve_gold_spans
from filinglens.evals.retrieval_metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from filinglens.index.retriever import HybridRetriever, rerank

from day7_dense_metrics import is_single_ticker

K_VALUES = [1, 5, 10]
CANDIDATE_POOL = 50


def run(chunker_name: str, verbose: bool = True) -> tuple[list[dict], list[dict]]:
    retriever = HybridRetriever(chunker_name)
    questions = load_golden_set()
    answerable = [q for q in questions if q["gold_chunk_ids"]]

    before, after = [], []
    for q in answerable:
        gold_spans = resolve_gold_spans(q)
        ticker_filter = q["ticker"] if is_single_ticker(q) else None

        candidates = retriever.search(
            q["question"], limit=CANDIDATE_POOL, candidate_pool=CANDIDATE_POOL, ticker=ticker_filter
        )
        before_relevance = [is_relevant(r, gold_spans) for r in candidates[:10]]
        before.append({"question": q, "relevance": before_relevance})

        reranked = rerank(q["question"], candidates, top_k=10)
        after_relevance = [is_relevant(r, gold_spans) for r in reranked]
        after.append({"question": q, "relevance": after_relevance})

    if verbose:
        print(f"=== {chunker_name} — hybrid, {len(answerable)} answerable questions ===\n")
        for label, per_query in [("before rerank", before), ("after rerank", after)]:
            print(f"--- {label} ---")
            for k in K_VALUES:
                hit = mean([hit_at_k(pq["relevance"], k) for pq in per_query])
                ndcg = mean([ndcg_at_k(pq["relevance"], k) for pq in per_query])
                print(f"hit@{k}={hit:.3f}  nDCG@{k}={ndcg:.3f}")
            mrr = mean([reciprocal_rank(pq["relevance"]) for pq in per_query])
            print(f"MRR={mrr:.3f}\n")

    return before, after


if __name__ == "__main__":
    run("section_aware")
