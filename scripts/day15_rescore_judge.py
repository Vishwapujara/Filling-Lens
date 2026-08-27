"""Re-score all 50 Day 15 answers with the improved judge prompt (see judge.py) —
the manual 15-question spot-check found the original prompt too willing to reward
refusal-shaped text without checking whether the gold answer was actually a refusal,
and prone to justification quality issues (quoting the system's answer instead of
comparing it to the gold answer's specific facts/numbers).

Reuses the already-generated system_answer/gold_answer pairs — only re-runs the
judge call, not generation. Checkpointed per-row with a "_rescored" marker (same
pattern as scripts/day14_rescore_faithfulness.py) so an interruption doesn't redo
already-fixed rows.

Run: python scripts/day15_rescore_judge.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.judge import judge_answer

RESULTS_PATH = DATA_DIR / "day15_judge_eval.json"
# Two rounds of prompt-fixing on llama-3.1-8b-instant traded one failure pattern for
# another (still ~6/15 wrong on manual spot-check) rather than converging — looks
# like a reasoning capability limit of this small model on this specific judging
# task, not a prompt-wording problem. Testing whether a stronger model does better
# on the identical prompt before concluding that. Note this re-judges the same
# llama-3.1-8b-instant-generated ANSWERS — only the judge model changes here.
EVAL_MODEL = "openai/gpt-oss-120b"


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

        old_score = r["score"]
        score, justification = judge_answer(
            r["question"], r["gold_answer"], r["system_answer"], model=EVAL_MODEL, trace_name="llm-judge-rescore"
        )
        r["score"] = score
        r["justification"] = justification
        r["_rescored"] = True

        if score != old_score:
            changed += 1
            print(f"{i + 1}/{len(results)} {old_score} -> {score}: {r['question'][:50]}")

        with RESULTS_PATH.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    scores = [r["score"] for r in results if r["score"] is not None]
    print(f"\nRe-scored {len(results)} questions, {changed} scores changed.")
    print(f"New avg judge score: {sum(scores) / len(scores):.2f}/5 over {len(scores)} scoreable answers")


if __name__ == "__main__":
    main()
