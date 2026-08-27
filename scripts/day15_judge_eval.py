"""Day 15: run the production grounded-QA prompt (citations enforced) on all 50
golden questions, then score each answer against its gold_answer with the LLM judge
(src/filinglens/evals/judge.py).

Checkpointed per question (resumable), same pattern as Days 13/14.

Run: python scripts/day15_judge_eval.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.golden_set import load_golden_set
from filinglens.evals.judge import judge_answer
from filinglens.generation.grounded_qa import answer_question

RESULTS_PATH = DATA_DIR / "day15_judge_eval.json"

# See FILINGLENS_FINAL_PLAN.md's Day 14 problem log for why: llama-3.3-70b-versatile
# (the production default) has only a 100k-tokens/day free-tier cap, nowhere near
# enough for 50 questions x (1 answer + 1 judge call). llama-3.1-8b-instant's
# 500k/day cap actually finished Day 14's 50-question eval, so reusing it here for
# the same reason — these judge scores describe this model's answers, not
# necessarily the production default's.
EVAL_MODEL = "llama-3.1-8b-instant"


def is_single_ticker(ticker: str) -> bool:
    return " vs " not in ticker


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
    results = _load_checkpoint()
    start_at = len(results)
    if start_at:
        print(f"Resuming from question {start_at + 1}/{len(questions)} ({start_at} already done)")

    for i in range(start_at, len(questions)):
        q = questions[i]
        ticker_filter = q["ticker"] if is_single_ticker(q["ticker"]) else None
        answer, _chunks = answer_question(
            q["question"], ticker=ticker_filter, model=EVAL_MODEL, trace_name="grounded-qa-day15-judge"
        )
        score, justification = judge_answer(q["question"], q["gold_answer"], answer.answer, model=EVAL_MODEL)

        results.append(
            {
                "question": q["question"],
                "ticker": q["ticker"],
                "category": q["category"],
                "difficulty": q["difficulty"],
                "gold_answer": q["gold_answer"],
                "system_answer": answer.answer,
                "score": score,
                "justification": justification,
            }
        )
        _save_checkpoint(results)  # save after every question — a crash mid-run must not lose scored questions
        print(f"{i + 1}/{len(questions)} [{q['category']}] {q['ticker']}: score={score} — {q['question'][:50]}")

    scores = [r["score"] for r in results if r["score"] is not None]
    unscoreable = len(results) - len(scores)
    print(f"\nAvg judge score: {sum(scores) / len(scores):.2f}/5 over {len(scores)} scoreable answers")
    if unscoreable:
        print(f"({unscoreable} unscoreable after retry)")
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
