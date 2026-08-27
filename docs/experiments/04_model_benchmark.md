# Experiment 04 — Two-model benchmark (Llama 3.3 70B vs gpt-oss-120b)

**Goal:** run the same 50 golden-set questions through two models and find out
whether a larger, explicitly-reasoning model actually produces better-grounded
answers on this task, and at what cost.

**Setup:** both models receive identical retrieved context — the winning Phase 2
config's chunks for all 50 questions, retrieved once and cached to
`data/day16_fixed_retrieval.json` — so the only variable is generation. Faithfulness
(claim-level support against the retrieved chunks) and judge scoring (1–5 vs. the
gold answer) both use `llama-3.1-8b-instant`, a third model, to avoid either
benchmarked model grading its own work.

> **Model substitution note:** the original plan called for
> `deepseek-r1-distill-llama-70b`, which is not available on this Groq account.
> `openai/gpt-oss-120b` is used instead — the largest reasoning-capable model
> actually available on the free tier. Every "DeepSeek" reference elsewhere in the
> project's planning docs should be read as gpt-oss-120b.

Reproduce: `python scripts/day16_model_benchmark.py` (generation, ~100 calls) then
`python scripts/day17_benchmark_metrics.py` (scoring, ~100 calls). Both are
checkpointed per (question, model) and safe to interrupt/resume.

## Results

| Metric | Llama 3.3 70B | gpt-oss-120b | Winner |
|---|---|---|---|
| Faithfulness (avg, n=50) | **0.956** | 0.947 | Llama 3.3 70B |
| Hallucination rate (judge < 3) | **4.0%** (2/50) | 6.0% (3/50) | Llama 3.3 70B |
| Cost / query | $0.00228 | **$0.00083** | gpt-oss-120b (2.8×) |
| p50 latency | **1,135 ms** | 28,056 ms | Llama 3.3 70B (24.7×) |
| Avg output tokens | 215 | 475 | — |

Latency was computed after excluding 3 retry-inflated outliers (>60s, network
stalls the retry logic self-healed from) from Llama's numbers; gpt-oss-120b had
none. Even without that adjustment, gpt-oss-120b is an order of magnitude slower —
its ~2.2× larger average output (explicit chain-of-thought before the answer) is
most of why.

### By category

| Category | n | Llama faithfulness | gpt-oss-120b faithfulness | Delta |
|---|---|---|---|---|
| risk_factors | 9 | 0.915 | 1.000 | **+0.085** |
| numeric_lookup | 9 | 0.965 | 1.000 | +0.035 |
| mdna_reasoning | 9 | 0.935 | 0.947 | +0.012 |
| unanswerable | 10 | 0.977 | 0.960 | −0.017 |
| cross_company | 6 | 0.944 | 0.869 | −0.075 |
| cross_year | 7 | 1.000 | 0.857 | **−0.143** |

gpt-oss-120b's explicit reasoning helped most on single-document questions
(risk factors, numeric lookups) and hurt most on multi-document synthesis
(cross-year, cross-company) — the opposite of what "more reasoning helps with
harder questions" would predict.

## Where gpt-oss-120b's reasoning helped

The clearest pattern: **Llama tends to write one broad claim covering multiple
citations, and the faithfulness scorer marks the whole claim unsupported if any
part of it isn't backed by a single chunk. gpt-oss-120b's reasoning step
decomposes the same fact into more, narrower claims, each traceable to one
citation.**

Q14 — *"What risk does JPMorgan Chase disclose regarding losses to debt and equity
holders if the firm entered resolution?"*

> Llama (faithfulness 0.57, 4/7 claims supported): *"...holders of its debt and
> equity securities will absorb losses [JPM FY2023 Item 1A], [JPM FY2024 Item 1A],
> [JPM FY2025 Item 1A]."*
>
> gpt-oss-120b (faithfulness 1.00, 7/7 claims supported): *"...holders of its debt
> and equity securities would absorb losses if the firm were to enter into a
> resolution [JPM FY2023 Item 1A]."*

Llama cited all three fiscal years for one claim, which the scorer treats as three
separate claims to verify against three separate chunks — and not all three
chunks state it identically. gpt-oss-120b scoped the same fact to a single
citation and got full credit. Same underlying pattern shows up in Q13 (Tesla EV
incentive risk, 0.67 → 1.00) and Q22 (Tesla FY2025 automotive margin decline,
0.67 → 1.00, where gpt-oss-120b's answer broke the margin decline into five
distinct, individually-cited drivers — ASP declines, adverse sales mix, higher
incentives, reduced deliveries, tariffs, lower fixed-cost absorption — versus
Llama's two-driver summary).

This is a real strength, but it's a claim-granularity effect, not necessarily a
"more correct" effect — a verbose, well-decomposed answer scores better on this
metric than a terse, correct one that happens to cite broadly.

## Where gpt-oss-120b's reasoning hurt

**Q32 — over-explaining away from the question.** *"How do Tesla and NVIDIA each
describe risks related to China and their supply chains in their 10-K risk
factors?"* gpt-oss-120b produced its longest answer in the benchmark (1,013 output
tokens, 28.7s) but never actually surfaced the China-specific risk language:

> *"NVIDIA lists supply-chain risks such as long manufacturing lead times,
> uncertain supply and capacity, and reliance on third-party suppliers... Tesla's
> risk factors describe the possibility of delays in launching and ramping
> production... but the excerpt does not specifically reference China-related
> risks [TSLA FY2023 Item 1]."*

Every claim it made was individually supported by the retrieved text (faithfulness
1.00), which is why this doesn't show up in the faithfulness column — but the
judge scored it 1/5: *"fails to mention China-related risks, which are key points
in the gold answer, and instead discusses unrelated risks."* This is the case the
two metrics are supposed to catch together: a **faithful but unhelpful** answer.
More output tokens didn't mean more relevant content — it meant more detail about
the wrong thing.

**Q39 — a faithfulness-metric artifact, not a real hallucination, worth flagging
honestly.** This question shows the single largest faithfulness drop in the whole
run (1.00 → 0.00), which looks alarming until you read the actual answer:

> gpt-oss-120b: *"I cannot answer this question from the filing because the
> excerpts include information on the drivers of Pfizer's total revenue change in
> fiscal 2023 but do not provide any details... for fiscal 2025."* (0 claims made,
> 0 supported — the scorer's 0/0 case reads as 0.0 faithfulness)

The judge scored this answer 4/5 — a correct refusal, essentially matching Llama's
5/5 refusal. The faithfulness scorer has no claims to check when a model correctly
declines to answer, so a 0/0 result renders as the same score as a fully
unsupported claim. This is a scorer limitation carried over unnoticed from Phase 4
(see [`docs/experiments`](.) faithfulness write-ups) — a correct refusal and a
sourceless hallucination are not the same failure mode, and the current metric
can't tell them apart. Anyone reading the raw 0.947 average for gpt-oss-120b should
know it's suppressed by at least this one known-good refusal.

**Cross-year and cross-company synthesis** were gpt-oss-120b's weakest categories
overall (−0.143 and −0.075). The pattern across both: more reasoning tokens
produced more claims, and each additional claim is one more chance to state a
figure or comparison that isn't precisely backed by the retrieved chunk — the same
mechanism that helped it on single-document questions works against it once two
documents' worth of numbers are being synthesized in one answer.

## A judge-noise caveat

Q28 (Tesla automotive vs. energy revenue mix) is worth naming even though it
didn't change either model's ranking: Llama and gpt-oss-120b reported
functionally the same FY2025 automotive figure (~$82.1B), matching the gold
answer's segment-revenue framing, yet Llama scored judge=4 and gpt-oss-120b
scored judge=2 for materially similar content. As in the
[memory ablation experiment](03_memory_ablation.md#where-memory-hurt-or-added-noise),
the judge is itself an LLM call and isn't perfectly consistent between two
similar-but-not-identical answers — a reason to trust the 50-question aggregate
hallucination rate more than any single question's judge score.

## Conclusion — why Llama remains the default

Llama 3.3 70B wins 3 of 4 metrics, and the two it wins by the widest margin are the
ones that matter for an interactive tool: faithfulness and latency. gpt-oss-120b's
only advantage — 2.8× lower cost per query — doesn't offset a 24.7× latency
penalty for a chat-style interface where a user is waiting on the response. The
quality gap between the two models is small (under 1 point of faithfulness, 2
points of hallucination rate) and at least partly explained by claim-granularity
and scorer-noise effects above rather than a clean "smarter model" story.

**If cost were the only constraint**, gpt-oss-120b is a reasonable choice — the
quality difference is within the noise this experiment can resolve. **If this were
a batch/offline pipeline** where nobody is watching a spinner for 28 seconds,
gpt-oss-120b's cheaper, more granular, better-decomposed claims on single-document
questions would make it worth a second look. For FilingLens's actual interactive
use case, Llama 3.3 70B stays the default.
