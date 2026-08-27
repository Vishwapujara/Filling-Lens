"""Day 16: two-model benchmark — LlamaRunner (llama-3.3-70b-versatile) vs
GptOssRunner (openai/gpt-oss-120b, substituted for the unavailable
deepseek-r1-distill-llama-70b — see FILINGLENS_BUILD_LOG.md's Day 14 problem log
and the Day 16 model-substitution note).

Step 1 fixes retrieval once per question and caches it to disk — both models
answer against byte-identical retrieved context, so any difference in the results
is generation quality, not retrieval luck. No LLM calls in this step (pure
retrieval), so it's safe to run regardless of Groq quota state.

Step 2 runs both models per question, checkpointing after EVERY (question, model)
pair rather than after each question — llama-3.3-70b-versatile has only a
100k-tokens/day free-tier cap (established on Day 14), so it will almost certainly
run out of quota before gpt-oss-120b does. Fine-grained checkpointing means one
model's progress is never lost waiting on the other's slower quota recovery.

Run: python scripts/day16_model_benchmark.py
"""

import json

from filinglens.config import DATA_DIR
from filinglens.evals.golden_set import load_golden_set
from filinglens.evals.model_benchmark import ModelRunner
from filinglens.index.retriever import retrieve

RESULTS_PATH = DATA_DIR / "day16_model_benchmark.json"
RETRIEVAL_CACHE_PATH = DATA_DIR / "day16_fixed_retrieval.json"

RUNNERS = {
    "llama-3.3-70b": ModelRunner("llama-3.3-70b-versatile", "llama-3.3-70b"),
    "gpt-oss-120b": ModelRunner("openai/gpt-oss-120b", "gpt-oss-120b"),
}


def is_single_ticker(ticker: str) -> bool:
    return " vs " not in ticker


def build_fixed_retrieval(questions: list[dict]) -> dict[str, list[dict]]:
    if RETRIEVAL_CACHE_PATH.exists():
        with RETRIEVAL_CACHE_PATH.open(encoding="utf-8") as f:
            return json.load(f)

    print(f"Fixing retrieval for {len(questions)} questions (one-time, no LLM calls)...")
    cache = {}
    for i, q in enumerate(questions):
        ticker_filter = q["ticker"] if is_single_ticker(q["ticker"]) else None
        chunks = retrieve(q["question"], filters={"ticker": ticker_filter} if ticker_filter else None, top_k=5)
        cache[str(i)] = chunks
        if (i + 1) % 10 == 0 or i + 1 == len(questions):
            print(f"  [{i + 1}/{len(questions)}]")

    with RETRIEVAL_CACHE_PATH.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    print(f"Saved fixed retrieval to {RETRIEVAL_CACHE_PATH}\n")
    return cache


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
    fixed_retrieval = build_fixed_retrieval(questions)

    results = _load_checkpoint()
    while len(results) < len(questions):
        q = questions[len(results)]
        results.append({"question": q["question"], "ticker": q["ticker"], "category": q["category"]})
    _save_checkpoint(results)

    for i, q in enumerate(questions):
        chunks = fixed_retrieval[str(i)]
        row = results[i]
        for model_key, runner in RUNNERS.items():
            if model_key in row:
                continue
            result = runner.run(q["question"], chunks)
            row[model_key] = {
                "answer": result.answer,
                "confidence": result.confidence,
                "citations": result.citations,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_ms": result.latency_ms,
            }
            _save_checkpoint(results)
            print(
                f"{i + 1}/{len(questions)} [{model_key}] [{q['category']}] {q['ticker']}: "
                f"{result.output_tokens} out-tok, {result.latency_ms:.0f}ms"
            )

    done_per_model = {k: sum(1 for r in results if k in r) for k in RUNNERS}
    print(f"\n{done_per_model} of {len(questions)} questions done per model")
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
