"""Day 14: RAGAS-style faithfulness + answer relevancy, run twice on the 50-question
golden set — once with the citation-enforcing production prompt (simple_qa.yaml,
Langfuse run id `eval_v2_with_citations`), once with citation enforcement removed
(simple_qa_no_citations.yaml, run id `eval_v1_no_citations`) — to measure the
faithfulness delta citation enforcement is responsible for.

Retrieval is run once per question and shared between both prompt variants (only the
system prompt differs, not the question), which halves the ~25s/question reranker
cost against running each condition as a fully separate pass.

Checkpointed per question (resumable): re-running picks up where it left off rather
than repeating already-scored questions.

Run: python scripts/day14_ragas_eval.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.answer_relevancy import answer_relevancy_score
from filinglens.evals.faithfulness import faithfulness_score
from filinglens.evals.golden_set import load_golden_set
from filinglens.generation.grounded_qa import PROMPT_PATH, answer_question
from filinglens.index.retriever import retrieve

NO_CITATIONS_PROMPT_PATH = PROMPT_PATH.parent / "simple_qa_no_citations.yaml"
RESULTS_PATH = DATA_DIR / "day14_ragas_eval.json"

RUN_WITH_CITATIONS = "eval_v2_with_citations"
RUN_NO_CITATIONS = "eval_v1_no_citations"

# llama-3.3-70b-versatile (the production default) has only a 100k-tokens/day free
# quota — at ~20k tokens/question (6 Groq calls, each with 5 retrieved chunks in
# context), that's enough for ~5 questions per reset, making it impractical to
# complete a 50-question eval on within days. llama-3.1-8b-instant's much larger
# 500k/day quota got 33/50 done before capping earlier today; both quotas have since
# reset, so we resume on llama-3.1-8b-instant (500k/day gives real headroom to finish)
# rather than restart yet again on a model that can only ever make token-limited
# incremental progress. Other dead ends (gemma2-9b-it: decommissioned;
# qwen/qwen3.6-27b: unpredictable <think>-tag truncation; openai/gpt-oss-20b: 200k/day
# cap) are preserved in data/day14_ragas_eval_*_partial*.json. The faithfulness/
# relevancy numbers below describe llama-3.1-8b-instant's response to citation
# enforcement, not necessarily the production default's.
EVAL_MODEL = "llama-3.1-8b-instant"


def is_single_ticker(question: dict) -> bool:
    # Cross-company golden questions use "TICKER1 vs TICKER2" — no single-ticker
    # filter applies, matching the Day 10 bake-off's convention for these questions.
    return " vs " not in question["ticker"]


def run_one_question(q: dict) -> dict:
    ticker_filter = q["ticker"] if is_single_ticker(q) else None
    chunks = retrieve(q["question"], filters={"ticker": ticker_filter} if ticker_filter else None, top_k=5)
    contexts = [c["text"] for c in chunks]

    with_ans, _ = answer_question(
        q["question"],
        chunks=chunks,
        prompt_path=PROMPT_PATH,
        trace_name=f"grounded-qa-{RUN_WITH_CITATIONS}",
        model=EVAL_MODEL,
    )
    without_ans, _ = answer_question(
        q["question"],
        chunks=chunks,
        prompt_path=NO_CITATIONS_PROMPT_PATH,
        trace_name=f"grounded-qa-{RUN_NO_CITATIONS}",
        model=EVAL_MODEL,
    )

    with_faith, with_sup, with_tot = faithfulness_score(
        with_ans.answer, contexts, trace_name=f"faithfulness-{RUN_WITH_CITATIONS}", model=EVAL_MODEL
    )
    without_faith, without_sup, without_tot = faithfulness_score(
        without_ans.answer, contexts, trace_name=f"faithfulness-{RUN_NO_CITATIONS}", model=EVAL_MODEL
    )

    with_rel = answer_relevancy_score(
        q["question"], with_ans.answer, trace_name=f"relevancy-{RUN_WITH_CITATIONS}", model=EVAL_MODEL
    )
    without_rel = answer_relevancy_score(
        q["question"], without_ans.answer, trace_name=f"relevancy-{RUN_NO_CITATIONS}", model=EVAL_MODEL
    )

    return {
        "question": q["question"],
        "ticker": q["ticker"],
        "category": q["category"],
        "with_citations": {
            "answer": with_ans.answer,
            "faithfulness": with_faith,
            "claims_supported": with_sup,
            "claims_total": with_tot,
            "answer_relevancy": with_rel,
        },
        "no_citations": {
            "answer": without_ans.answer,
            "faithfulness": without_faith,
            "claims_supported": without_sup,
            "claims_total": without_tot,
            "answer_relevancy": without_rel,
        },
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
    results = _load_checkpoint()
    start_at = len(results)
    if start_at:
        print(f"Resuming from question {start_at + 1}/{len(questions)} ({start_at} already done)")

    for i in range(start_at, len(questions)):
        q = questions[i]
        result = run_one_question(q)
        results.append(result)
        _save_checkpoint(results)  # save after every question — a crash mid-run must not lose scored questions
        w, n = result["with_citations"], result["no_citations"]
        print(
            f"{i + 1}/{len(questions)} [{q['category']}] {q['ticker']}: "
            f"with_cite faith={w['faithfulness']:.2f} rel={w['answer_relevancy']:.2f} | "
            f"no_cite faith={n['faithfulness']:.2f} rel={n['answer_relevancy']:.2f} — {q['question'][:50]}"
        )

    with_faiths = [r["with_citations"]["faithfulness"] for r in results]
    without_faiths = [r["no_citations"]["faithfulness"] for r in results]
    with_rels = [r["with_citations"]["answer_relevancy"] for r in results]
    without_rels = [r["no_citations"]["answer_relevancy"] for r in results]

    def avg(xs):
        return sum(xs) / len(xs)

    print(f"\n=== Results over {len(results)} questions ===")
    print(
        f"Faithfulness     — no citations: {avg(without_faiths):.3f}  |  with citations: {avg(with_faiths):.3f}"
        f"  |  delta: {avg(with_faiths) - avg(without_faiths):+.3f}"
    )
    print(
        f"Answer relevancy — no citations: {avg(without_rels):.3f}  |  with citations: {avg(with_rels):.3f}"
        f"  |  delta: {avg(with_rels) - avg(without_rels):+.3f}"
    )
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
