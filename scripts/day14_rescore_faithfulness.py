"""Re-score faithfulness for the 44 already-generated Day 14 answers using the fixed
scorer (retry-on-malformed-response, added after the original run showed ~16% of
questions hitting a 0/0 "unscoreable" result from scorer flakiness, not real
unfaithfulness — see FILINGLENS_FINAL_PLAN.md's Day 14 status section).

Reuses the already-generated answer text and re-retrieves the same context
(retrieval is deterministic given the same question/ticker) rather than re-running
generation — this only costs the faithfulness Groq calls, not the full
6-calls-per-question pipeline, so it's cheap against today's tight daily quotas.

Checkpointed per question (saves after every question): safe to interrupt and rerun.

Run: python scripts/day14_rescore_faithfulness.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.faithfulness import faithfulness_score
from filinglens.index.retriever import retrieve

RESULTS_PATH = DATA_DIR / "day14_ragas_eval.json"
EVAL_MODEL = "llama-3.1-8b-instant"  # matches the model these 44 answers were generated with


def is_single_ticker(ticker: str) -> bool:
    return " vs " not in ticker


def main():
    with RESULTS_PATH.open(encoding="utf-8") as f:
        results = json.load(f)

    already_done = sum(1 for r in results if r.get("_rescored"))
    if already_done:
        print(f"Resuming: {already_done}/{len(results)} already rescored")

    changed = 0
    for i, r in enumerate(results):
        if r.get("_rescored"):
            continue
        ticker_filter = r["ticker"] if is_single_ticker(r["ticker"]) else None
        chunks = retrieve(r["question"], filters={"ticker": ticker_filter} if ticker_filter else None, top_k=5)
        contexts = [c["text"] for c in chunks]

        for key in ("with_citations", "no_citations"):
            old_score = r[key]["faithfulness"]
            score, supported, total = faithfulness_score(
                r[key]["answer"], contexts, model=EVAL_MODEL, trace_name=f"faithfulness-rescore-{key}"
            )
            r[key]["faithfulness"] = score
            r[key]["claims_supported"] = supported
            r[key]["claims_total"] = total
            if abs(score - old_score) > 1e-9:
                changed += 1
                print(f"{i + 1}/{len(results)} [{key}] {old_score:.2f} -> {score:.2f}: {r['question'][:50]}")

        r["_rescored"] = True
        with RESULTS_PATH.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nRe-scored {len(results)} questions, {changed} faithfulness values changed.")


if __name__ == "__main__":
    main()
