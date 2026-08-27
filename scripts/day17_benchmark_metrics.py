"""Day 17: compute faithfulness, hallucination rate (judge scores < 3), cost/query,
and p50 latency for both Day 16 benchmark models (llama-3.3-70b, gpt-oss-120b).

Faithfulness and judge scoring both use llama-3.1-8b-instant (separate from either
benchmarked model, avoiding self-evaluation bias, and matching the model already
used for Day 14/15's eval scoring) against the same fixed retrieval context and
gold answers used to generate the Day 16 answers in the first place.

Checkpointed per (question, model) — same resumable pattern as every other eval
script this project uses.

Run: python scripts/day17_benchmark_metrics.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.faithfulness import faithfulness_score
from filinglens.evals.golden_set import load_golden_set
from filinglens.evals.judge import judge_answer

BENCHMARK_PATH = DATA_DIR / "day16_model_benchmark.json"
RETRIEVAL_CACHE_PATH = DATA_DIR / "day16_fixed_retrieval.json"
RESULTS_PATH = DATA_DIR / "day17_benchmark_eval.json"

EVAL_MODEL = "llama-3.1-8b-instant"
MODEL_KEYS = ["llama-3.3-70b", "gpt-oss-120b"]

# Retry-inflated latency outliers found in the Day 16 data — real network stalls the
# retry logic self-healed from, not representative of a normal single call. Excluded
# from p50 latency with this explicit, documented threshold rather than silently.
LATENCY_OUTLIER_THRESHOLD_MS = 60_000

PRICING_PER_M_TOKENS = {
    # Source: cross-verified across two independent pricing aggregators
    # (cloudzero.com/blog/groq-pricing, groq.com pricing search results) as of
    # 2026-08-15 — Groq's own pricing page did not render a pricing table via
    # fetch. Re-verify before quoting externally if pricing may have changed.
    "llama-3.3-70b": {"input": 0.59, "output": 0.79},
    "gpt-oss-120b": {"input": 0.15, "output": 0.60},
}


def _load_checkpoint() -> list[dict]:
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_checkpoint(results: list[dict]) -> None:
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main():
    questions = load_golden_set()
    with BENCHMARK_PATH.open(encoding="utf-8") as f:
        benchmark = json.load(f)
    with RETRIEVAL_CACHE_PATH.open(encoding="utf-8") as f:
        retrieval_cache = json.load(f)

    results = _load_checkpoint()
    while len(results) < len(questions):
        i = len(results)
        results.append({"question": questions[i]["question"], "category": questions[i]["category"]})
    _save_checkpoint(results)

    for i, q in enumerate(questions):
        contexts = [c["text"] for c in retrieval_cache[str(i)]]
        row = results[i]

        for model_key in MODEL_KEYS:
            if model_key in row:
                continue
            answer_text = benchmark[i][model_key]["answer"]

            faith_score, supported, total = faithfulness_score(answer_text, contexts, model=EVAL_MODEL)
            judge_score, judge_justification = judge_answer(q["question"], q["gold_answer"], answer_text, model=EVAL_MODEL)

            row[model_key] = {
                "faithfulness": faith_score,
                "claims_supported": supported,
                "claims_total": total,
                "judge_score": judge_score,
                "judge_justification": judge_justification,
            }
            _save_checkpoint(results)
            print(
                f"{i + 1}/{len(questions)} [{model_key}] [{q['category']}]: "
                f"faith={faith_score:.2f} judge={judge_score}"
            )

    # --- Aggregate metrics ---
    print("\n=== Day 17 benchmark metrics ===")
    for model_key in MODEL_KEYS:
        faiths = [r[model_key]["faithfulness"] for r in results]
        judge_scores = [r[model_key]["judge_score"] for r in results if r[model_key]["judge_score"] is not None]
        hallucination_rate = sum(1 for s in judge_scores if s < 3) / len(judge_scores) if judge_scores else None

        bench_rows = [benchmark[i][model_key] for i in range(len(questions))]
        latencies = [r["latency_ms"] for r in bench_rows]
        clean_latencies = sorted(l for l in latencies if l < LATENCY_OUTLIER_THRESHOLD_MS)
        n_outliers = len(latencies) - len(clean_latencies)
        p50_latency = clean_latencies[len(clean_latencies) // 2] if clean_latencies else None

        avg_input_tok = sum(r["input_tokens"] for r in bench_rows) / len(bench_rows)
        avg_output_tok = sum(r["output_tokens"] for r in bench_rows) / len(bench_rows)
        price = PRICING_PER_M_TOKENS[model_key]
        cost_per_query = (avg_input_tok * price["input"] + avg_output_tok * price["output"]) / 1_000_000

        print(f"\n{model_key}:")
        print(f"  Faithfulness (avg over {len(faiths)}): {sum(faiths) / len(faiths):.3f}")
        print(f"  Hallucination rate (judge<3, n={len(judge_scores)}): {hallucination_rate:.3f}" if hallucination_rate is not None else "  Hallucination rate: n/a")
        print(f"  Cost/query: ${cost_per_query:.6f}  (avg {avg_input_tok:.0f} in-tok, {avg_output_tok:.0f} out-tok)")
        print(f"  p50 latency: {p50_latency:.0f}ms  ({n_outliers} outlier(s) >{LATENCY_OUTLIER_THRESHOLD_MS}ms excluded)")

    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
