"""Day 7 (part 2): run hit@k, MRR, and nDCG (hand-rolled, see
src/filinglens/evals/retrieval_metrics.py) against the golden set using dense
retrieval only, on the section-aware chunker.

Run: python scripts/day7_dense_metrics.py
"""

from collections import defaultdict

from filinglens.evals.golden_set import is_relevant, load_golden_set, resolve_gold_spans
from filinglens.evals.retrieval_metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from filinglens.index.retriever import DenseRetriever

K_VALUES = [1, 5, 10]


def is_single_ticker(question: dict) -> bool:
    return " vs " not in question["ticker"]


def run(chunker_name: str, top_k: int = 10, verbose: bool = True) -> list[dict]:
    retriever = DenseRetriever(chunker_name)
    questions = load_golden_set()
    answerable = [q for q in questions if q["gold_chunk_ids"]]

    per_query = []
    for q in answerable:
        gold_spans = resolve_gold_spans(q)
        ticker_filter = q["ticker"] if is_single_ticker(q) else None
        retrieved = retriever.search(q["question"], limit=top_k, ticker=ticker_filter)
        relevance = [is_relevant(r, gold_spans) for r in retrieved]
        per_query.append({"question": q, "relevance": relevance})

    if verbose:
        print(f"=== {chunker_name} — dense only ({len(answerable)} answerable questions) ===")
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

        zero_hits = [pq["question"] for pq in per_query if not any(pq["relevance"])]
        if zero_hits:
            print(f"\n{len(zero_hits)} question(s) with 0 hits in top {top_k}:")
            for q in zero_hits:
                print(f"  [{q['category']}] {q['ticker']} {q['fiscal_year']}: {q['question'][:80]}")

    return per_query


if __name__ == "__main__":
    run("section_aware")
