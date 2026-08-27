"""Day 10b: adds a true vectorless (BM25-only) retrieval mode to the Day 10
bake-off, to back the "vectorless vs vector vs hybrid" framing with a real measured
number instead of an invented one (see FILINGLENS_BUILD_LOG.md's Day 10 status
note — the original bake-off only ran {dense, hybrid, hybrid+rerank}, never a pure
BM25-only config).

Extends the same data/bakeoff_results.json produced by day10_bakeoff.py with three
new "{chunker}/sparse" entries — BM25-only, no dense vectors, no reranker. No LLM
calls at all (pure retrieval), so this doesn't touch any Groq quota.

Filters by ticker client-side (fetch FETCH_LIMIT unfiltered, then filter+truncate in
Python) rather than passing a Qdrant payload filter alongside the sparse query: a
server-side ticker-filtered sparse search panics Qdrant on the section_aware
collection specifically ("OffsetZero" — looks tied to 3 points that never finished
indexing there, 3583/3586 indexed per /collections). Unfiltered sparse search works
fine on every collection, so this sidesteps the bug entirely rather than debugging
Qdrant's internals — applied to all 3 chunkers for methodological consistency, not
just the broken one.

Run: python scripts/day10b_vectorless_bakeoff.py
"""

import json
import time
from collections import defaultdict
from functools import partial

from filinglens.config import DATA_DIR
from filinglens.evals.golden_set import is_relevant, load_golden_set, resolve_gold_spans
from filinglens.evals.retrieval_metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from filinglens.index.retriever import SparseRetriever
from filinglens.ingestion.chunkers import CHUNKERS

print = partial(print, flush=True)  # noqa: A001 - force real-time output when redirected to a file

K_VALUES = [1, 5, 10]
FETCH_LIMIT = 200  # unfiltered candidates fetched before client-side ticker filtering


def is_single_ticker(question: dict) -> bool:
    return " vs " not in question["ticker"]


def run_sparse_config(chunker_name: str, questions: list[dict]) -> list[dict]:
    sparse = SparseRetriever(chunker_name)
    per_query = []
    start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        gold_spans = resolve_gold_spans(q)
        ticker_filter = q["ticker"] if is_single_ticker(q) else None

        candidates = sparse.search(q["question"], limit=FETCH_LIMIT, ticker=None)
        if ticker_filter:
            candidates = [c for c in candidates if c["ticker"] == ticker_filter]
        retrieved = candidates[:10]

        relevance = [is_relevant(r, gold_spans) for r in retrieved]
        per_query.append({"question": q, "relevance": relevance})
        if i % 10 == 0 or i == len(questions):
            elapsed = time.perf_counter() - start
            print(f"    [{i}/{len(questions)}] elapsed={elapsed:.1f}s")
    return per_query


def summarize(per_query: list[dict]) -> dict:
    summary = {}
    for k in K_VALUES:
        summary[f"hit@{k}"] = mean([hit_at_k(pq["relevance"], k) for pq in per_query])
        summary[f"ndcg@{k}"] = mean([ndcg_at_k(pq["relevance"], k) for pq in per_query])
    summary["mrr"] = mean([reciprocal_rank(pq["relevance"]) for pq in per_query])

    by_category = defaultdict(list)
    for pq in per_query:
        by_category[pq["question"]["category"]].append(hit_at_k(pq["relevance"], 5))
    summary["by_category"] = {cat: mean(hits) for cat, hits in sorted(by_category.items())}
    return summary


RESULTS_PATH = DATA_DIR / "bakeoff_results.json"


def main():
    questions = load_golden_set()
    answerable = [q for q in questions if q["gold_chunk_ids"]]
    print(f"Running vectorless (BM25-only) bake-off on {len(answerable)} answerable questions\n")

    results = {}
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(encoding="utf-8") as f:
            results = json.load(f)

    for chunker_name in CHUNKERS:
        label = f"{chunker_name}/sparse"
        if label in results:
            print(f"Skipping {label} (already done)")
            continue
        print(f"Running {label}...")
        per_query = run_sparse_config(chunker_name, answerable)
        results[label] = summarize(per_query)
        with RESULTS_PATH.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print("\n=== Vectorless (BM25-only) results ===")
    header = f"{'chunker':20} {'hit@1':>7} {'hit@5':>7} {'hit@10':>7} {'ndcg@5':>7} {'mrr':>7}"
    print(header)
    for chunker_name in CHUNKERS:
        s = results[f"{chunker_name}/sparse"]
        print(f"{chunker_name:20} {s['hit@1']:.3f}  {s['hit@5']:.3f}  {s['hit@10']:.3f}  {s['ndcg@5']:.3f}  {s['mrr']:.3f}")

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
