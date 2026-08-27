"""Day 10: run all 9 configs (3 chunkers x {dense, hybrid, hybrid+reranker}) against
the full golden set, report hit@k/MRR/nDCG per config and per category, and pick the
winner by hit@5.

Run: python scripts/day10_bakeoff.py
"""

import json
import time
from collections import defaultdict
from functools import partial

from filinglens.config import DATA_DIR
from filinglens.evals.golden_set import is_relevant, load_golden_set, resolve_gold_spans
from filinglens.evals.retrieval_metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from filinglens.index.retriever import DenseRetriever, HybridRetriever, rerank
from filinglens.ingestion.chunkers import CHUNKERS

print = partial(print, flush=True)  # noqa: A001 - force real-time output when redirected to a file

K_VALUES = [1, 5, 10]
CANDIDATE_POOL = 50
MODES = ["dense", "hybrid", "hybrid_rerank"]


def is_single_ticker(question: dict) -> bool:
    return " vs " not in question["ticker"]


def run_config(chunker_name: str, mode: str, questions: list[dict]) -> list[dict]:
    dense = DenseRetriever(chunker_name)
    hybrid = HybridRetriever(chunker_name) if mode != "dense" else None

    per_query = []
    start = time.perf_counter()
    for i, q in enumerate(questions, start=1):
        gold_spans = resolve_gold_spans(q)
        ticker_filter = q["ticker"] if is_single_ticker(q) else None

        if mode == "dense":
            retrieved = dense.search(q["question"], limit=10, ticker=ticker_filter)
        elif mode == "hybrid":
            retrieved = hybrid.search(q["question"], limit=10, candidate_pool=CANDIDATE_POOL, ticker=ticker_filter)
        else:  # hybrid_rerank
            candidates = hybrid.search(
                q["question"], limit=CANDIDATE_POOL, candidate_pool=CANDIDATE_POOL, ticker=ticker_filter
            )
            retrieved = rerank(q["question"], candidates, top_k=10)

        relevance = [is_relevant(r, gold_spans) for r in retrieved]
        per_query.append({"question": q, "relevance": relevance})

        if i % 10 == 0 or i == len(questions):
            elapsed = time.perf_counter() - start
            rate = elapsed / i
            remaining = rate * (len(questions) - i)
            print(f"    [{i}/{len(questions)}] elapsed={elapsed / 60:.1f}min "
                  f"est_remaining={remaining / 60:.1f}min ({rate:.1f}s/question)")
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
    print(
        f"Running bake-off on {len(answerable)} answerable questions "
        f"({len(questions) - len(answerable)} unanswerable excluded)\n"
    )

    # Resumable: reload whatever configs already finished (e.g. from an interrupted
    # run) and skip them, so a crash/sleep mid-run doesn't cost the whole ~1hr job.
    results = {}
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(encoding="utf-8") as f:
            results = json.load(f)
        if results:
            print(f"Resuming — {len(results)} config(s) already done: {sorted(results)}\n")

    for chunker_name in CHUNKERS:
        for mode in MODES:
            label = f"{chunker_name}/{mode}"
            if label in results:
                print(f"Skipping {label} (already done)")
                continue
            print(f"Running {label}...")
            per_query = run_config(chunker_name, mode, answerable)
            results[label] = summarize(per_query)
            with RESULTS_PATH.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print("\n=== Bake-off results ===")
    header = f"{'config':30} {'hit@1':>7} {'hit@5':>7} {'hit@10':>7} {'ndcg@5':>7} {'mrr':>7}"
    print(header)
    for label, s in sorted(results.items(), key=lambda kv: -kv[1]["hit@5"]):
        print(f"{label:30} {s['hit@1']:.3f}  {s['hit@5']:.3f}  {s['hit@10']:.3f}  {s['ndcg@5']:.3f}  {s['mrr']:.3f}")

    winner_label, winner_summary = max(results.items(), key=lambda kv: kv[1]["hit@5"])
    print(f"\nWinner: {winner_label} (hit@5={winner_summary['hit@5']:.3f})")
    print(f"Checkpoint target: hit@5 >= 0.80 -> {'PASS' if winner_summary['hit@5'] >= 0.80 else 'FAIL, debug before moving on'}")

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full results to {RESULTS_PATH}")

    return results


if __name__ == "__main__":
    main()
