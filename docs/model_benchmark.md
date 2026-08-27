# Model Benchmark — Llama 3.3 70B vs gpt-oss-120b

Both models received **identical retrieved context** for all 50 golden-set questions
(the winning Phase 2 retrieval config, cached once to `data/day16_fixed_retrieval.json`
and reused for every call) so the comparison isolates generation quality from
retrieval quality. Faithfulness and judge scoring both use a third model,
`llama-3.1-8b-instant`, to avoid either benchmarked model scoring its own answers.

Reproduce: `python scripts/day16_model_benchmark.py` then
`python scripts/day17_benchmark_metrics.py` (both checkpointed per question/model,
safe to interrupt and resume). Raw data: `data/day16_model_benchmark.json` (answers,
tokens, latency), `data/day17_benchmark_eval.json` (faithfulness + judge scores).

## Results (50 questions)

| Metric | Llama 3.3 70B | gpt-oss-120b | Winner |
|---|---|---|---|
| Faithfulness (RAGAS-style, avg) | **0.956** | 0.947 | Llama 3.3 70B |
| Hallucination rate (judge score < 3) | **4.0%** | 6.0% | Llama 3.3 70B |
| Cost / query | $0.00228 | **$0.00083** | gpt-oss-120b (2.8× cheaper) |
| p50 latency | **1,135 ms** | 28,056 ms | Llama 3.3 70B (24.7× faster) |

Avg tokens/query: Llama 3.3 70B — 3,584 in / 215 out. gpt-oss-120b — 3,602 in / 475 out
(gpt-oss-120b's explicit chain-of-thought reasoning roughly doubles output length,
which is also most of why it's slower despite Groq's inference speed).

**Winner overall: Llama 3.3 70B.** It wins 3 of 4 metrics, including the two that
matter most for an interactive tool — faithfulness and latency. gpt-oss-120b's only
advantage is per-query cost, and the quality gap it would be trading against is small
(0.9 points of faithfulness, 2 points of hallucination rate) but the latency gap is
not (24.7×). See [`docs/experiments/04_model_benchmark.md`](experiments/04_model_benchmark.md)
for the category breakdown and specific examples of where each model won and lost.

## When you'd pick the other one

- **Cost is the only constraint:** gpt-oss-120b — 2.8× cheaper per query, and the
  faithfulness/hallucination gap is small enough to be within run-to-run noise for
  most use cases.
- **Quality is the only constraint:** Llama 3.3 70B — highest faithfulness, lowest
  hallucination rate, *and* the query completes in about 1/25th the time, so there's
  no real latency-for-quality trade to make.
- **Interactive, user-facing tool (FilingLens's actual case):** Llama 3.3 70B. A
  28-second p50 response time is not viable for a chat-style interface no matter what
  it buys in cost savings.
