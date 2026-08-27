"""Day 13: memory ablation. Build 20 two-turn (initial question, follow-up question)
conversations from the golden set, run each follow-up twice — once with long-term
memory enabled, once disabled — and score faithfulness (RAGAS-style, see
src/filinglens/evals/faithfulness.py).

Checkpoints after every pair and is resumable (Groq's free tier has a 100K
tokens/day cap, easy to hit mid-run) — re-running picks up where it left off rather
than repeating already-scored pairs.

Run: python scripts/day13_memory_ablation.py
"""

import json

from groq import RateLimitError

from filinglens.config import DATA_DIR
from filinglens.evals.faithfulness import faithfulness_score
from filinglens.evals.golden_set import load_golden_set
from filinglens.generation.grounded_qa import answer_question
from filinglens.memory.long_term import ask_with_memory, clear_ticker_memory, format_memory_context, retrieve_findings

SINGLE_TICKER_CATEGORIES = {"numeric_lookup", "risk_factors", "mdna_reasoning"}
TARGET_PAIRS = 20
RESULTS_PATH = DATA_DIR / "memory_ablation_raw.json"


def build_followup_pairs() -> list[dict]:
    questions = load_golden_set()
    pool = [q for q in questions if q["category"] in SINGLE_TICKER_CATEGORIES and q["gold_chunk_ids"]]

    by_ticker: dict[str, list[dict]] = {}
    for q in pool:
        by_ticker.setdefault(q["ticker"], []).append(q)

    pairs = []
    for ticker, qs in sorted(by_ticker.items()):
        for i in range(len(qs) - 1):
            pairs.append((ticker, qs[i], qs[i + 1]))
        if len(qs) >= 3:
            pairs.append((ticker, qs[-1], qs[0]))

    followups = []
    for ticker, turn1, turn2 in pairs:
        followups.append(
            {
                "ticker": ticker,
                "turn1_question": turn1["question"],
                "turn1_category": turn1["category"],
                "turn2_question": f"Following up on our previous discussion about {ticker} — {turn2['question']}",
                "turn2_category": turn2["category"],
            }
        )
        if len(followups) >= TARGET_PAIRS:
            break
    return followups[:TARGET_PAIRS]


# llama-3.3-70b-versatile (the app's normal default) hit its free-tier daily token
# cap partway through building this experiment. Using a separate model here — one not
# needed for the Day 16/17 multi-model benchmark — keeps that quota untouched and lets
# this experiment run today instead of waiting out a slow-draining rolling 24h window.
ABLATION_MODEL = "llama-3.1-8b-instant"


def run_one_pair(pair: dict, use_memory: bool) -> dict:
    ticker = pair["ticker"]
    clear_ticker_memory(ticker)  # isolate this pair from any earlier reuse of the same ticker

    if use_memory:
        ask_with_memory(pair["turn1_question"], ticker=ticker, use_memory=True, model=ABLATION_MODEL)
        findings = retrieve_findings(pair["turn2_question"], ticker=ticker)
        memory_context = format_memory_context(findings)
        turn2_answer, turn2_chunks = answer_question(
            pair["turn2_question"], ticker=ticker, memory_context=memory_context, model=ABLATION_MODEL
        )
    else:
        answer_question(pair["turn1_question"], ticker=ticker, model=ABLATION_MODEL)
        turn2_answer, turn2_chunks = answer_question(pair["turn2_question"], ticker=ticker, model=ABLATION_MODEL)

    contexts = [c["text"] for c in turn2_chunks]
    score, supported, total_claims = faithfulness_score(turn2_answer.answer, contexts, model=ABLATION_MODEL)

    return {
        "pair": pair,
        "answer": turn2_answer.answer,
        "reasoning": turn2_answer.reasoning,
        "confidence": turn2_answer.confidence,
        "contexts": contexts,
        "faithfulness": score,
        "claims_supported": supported,
        "claims_total": total_claims,
    }


def run_condition(pairs: list[dict], use_memory: bool, existing: list[dict], checkpoint: dict, key: str) -> list[dict]:
    label = "WITH memory" if use_memory else "WITHOUT memory"
    results = list(existing)
    start_at = len(results)
    if start_at:
        print(f"  [{label}] resuming from pair {start_at + 1}/{len(pairs)} ({start_at} already done)")

    for i in range(start_at, len(pairs)):
        pair = pairs[i]
        try:
            result = run_one_pair(pair, use_memory)
        except RateLimitError as e:
            print(f"\n  [{label}] hit Groq's rate limit at pair {i + 1}/{len(pairs)}: {e}")
            print(f"  Progress saved — re-run this script to resume from pair {i + 1}.")
            raise
        results.append(result)
        # Save after every pair, not just when the whole condition finishes — a crash
        # (rate limit, network blip) mid-loop must not lose pairs already scored.
        checkpoint[key] = results
        _save_checkpoint(checkpoint)
        print(f"  [{label}] {i + 1}/{len(pairs)} {pair['ticker']}: faithfulness={result['faithfulness']:.2f} "
              f"({result['claims_supported']}/{result['claims_total']} claims) — {pair['turn2_question'][:60]}")

    return results


def _load_checkpoint() -> dict:
    if RESULTS_PATH.exists():
        with RESULTS_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    return {"without_memory": [], "with_memory": []}


def _save_checkpoint(data: dict) -> None:
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    pairs = build_followup_pairs()
    print(f"Built {len(pairs)} follow-up pairs across {len({p['ticker'] for p in pairs})} tickers\n")

    checkpoint = _load_checkpoint()

    print("=== Running WITHOUT memory ===")
    checkpoint["without_memory"] = run_condition(
        pairs, use_memory=False, existing=checkpoint["without_memory"], checkpoint=checkpoint, key="without_memory"
    )

    print("\n=== Running WITH memory ===")
    checkpoint["with_memory"] = run_condition(
        pairs, use_memory=True, existing=checkpoint["with_memory"], checkpoint=checkpoint, key="with_memory"
    )

    without, with_mem = checkpoint["without_memory"], checkpoint["with_memory"]
    if len(without) == len(pairs) and len(with_mem) == len(pairs):
        without_avg = sum(r["faithfulness"] for r in without) / len(without)
        with_avg = sum(r["faithfulness"] for r in with_mem) / len(with_mem)
        print(f"\nAverage faithfulness WITHOUT memory: {without_avg:.3f}")
        print(f"Average faithfulness WITH memory:    {with_avg:.3f}")
        print(f"Delta: {with_avg - without_avg:+.3f}")

    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
