# Experiment 03 — Memory ablation

**Goal:** run the same 20 same-ticker follow-up questions twice — once with long-term
memory (`src/filinglens/memory/long_term.py`) enabled, once disabled — and measure the
faithfulness delta (RAGAS-style scorer, see `src/filinglens/evals/faithfulness.py`).

Reproduce: `python scripts/day13_memory_ablation.py` (checkpointed per-pair in
`data/memory_ablation_raw.json`; safe to interrupt and resume).

**Setup:** 20 two-turn pairs built from the golden set's `numeric_lookup`,
`risk_factors`, and `mdna_reasoning` questions, grouped by ticker (8 tickers: AAPL,
AMD, JPM, MSFT, NFLX, NVDA, PFE, TSLA) so every pair's turn 1 and turn 2 are about the
*same* company. Before each pair, `clear_ticker_memory(ticker)` wipes any leftover
memory so pairs don't contaminate each other. Generation and scoring both use
`llama-3.1-8b-instant` rather than the app's default `llama-3.3-70b-versatile` —
purely to keep this experiment on a separate Groq free-tier quota from the Day 16/17
model benchmark, not a methodology choice. That matters for interpreting the numbers
below: this is a smaller, noisier model than production, run at whatever temperature
the default prompt uses (no sweep here — see the note on scorer variance).

## Results

| Condition | Avg. faithfulness (20 pairs) |
|---|---|
| Without memory | 0.875 |
| With memory | 0.990 |
| **Delta** | **+0.115** |

Zero pairs regressed. Every delta across the 20 pairs was ≥ 0 — memory never made a
same-ticker follow-up answer measurably less faithful in this run.

## Where memory helped

**TSLA — the clearest case: refusal → correct answer.** Turn 1 asked why Tesla's
automotive gross margin declined in FY2025; turn 2 asked for worldwide headcount as of
December 31, 2025. Without memory, the model got tangled across fiscal years and
declined to answer:

> *"This cannot be fully answered from the 2025 filing — the Item 1 discussion
> mentions a competitive edge from workforce attractiveness, but the actual employee
> headcount is stated in the Item 1 of previous years, e.g., [TSLA FY2023 Item 1] and
> [TSLA FY2024 Item 1] mention it, but not for 2025..."* (faithfulness 0.00 — no
> claims made at all)

With memory, it answered directly and correctly:

> *"Tesla's worldwide employee headcount as of December 31, 2025 was 134,785 [TSLA
> FY2025 Item 1]"* (faithfulness 1.00)

The interesting part: **the retrieved context was byte-for-byte identical in both
runs** — same 5 chunks, same order (checked directly against `contexts` in the raw
results). Memory didn't fetch a better chunk here; it changed what the model *did*
with the same chunk. The without-memory reasoning trace second-guesses itself across
three fiscal years before giving up; the with-memory trace goes straight to the
Human Capital Resources section of the FY2025 chunk and reads the number off it. The
prior turn's stored finding (about gross margin drivers) has nothing to do with
headcount — so this looks less like "memory supplied the fact" and more like
**memory context anchors the model into a more decisive, committed answering mode**,
at least for this smaller model.

**AAPL — Digital Markets Act → gross margin.** Without memory, the model answered the
gross margin follow-up in isolation and made an extra unsupported claim about "cost
mix" that wasn't in the retrieved context (faithfulness 0.50). With memory carrying
forward the DMA discussion, the second answer stayed tightly scoped to what the
context actually said (faithfulness 1.00). Same pattern as TSLA: fewer, more
conservative claims once a prior finding is present as an anchor.

## Where memory hurt or added noise

**None observed in this run — by design, not by luck.** Every pair in this
experiment is same-ticker, and `clear_ticker_memory` resets state before each pair
runs, so there was no way for a finding from a *different* company's session to leak
into an answer here. `retrieve_findings` is already scoped by an exact-match `ticker`
filter (`src/filinglens/memory/long_term.py:71-76`), which should prevent
cross-ticker leakage by construction — but this experiment doesn't exercise that path
at all, so "the filter works" is still an untested claim, not a measured one. That's
the honest gap in this write-up: the plan's premise (memory could hurt when a
different ticker's finding surfaces) was never actually at risk of showing up in this
data.

**A real caveat worth flagging instead: some of the delta is scorer noise, not
generation quality.** Two pairs (AMD patent counts, NVDA employee count) produced
*nearly identical* answer text with and without memory — same numbers, same
citation, trivially different phrasing ("5,600 patent applications pending" vs "5,600
pending patent applications") — yet the faithfulness scorer decomposed them into a
different number of claims each time (17 vs. 3 claims for the AMD pair) and scored
them 0.82 vs 1.00. The claim-decomposition step is itself an LLM call and isn't fully
deterministic. This doesn't invalidate the +0.115 headline number — the two clearest
examples above (TSLA, AAPL) show real content differences, not just scorer noise —
but it means the true effect size is somewhat smaller than 0.115 once decomposition
variance is accounted for, and a single run of 20 pairs isn't enough to separate the
two cleanly.

## Conclusion — is the latency cost worth it?

For same-ticker follow-up questions, yes. The cost is one extra Groq call (memory
extraction, ~1 short completion) after every answer and one Qdrant query (fast, local)
before every answer — small next to the reranker's ~25s/question retrieval cost, and
it measurably reduced both outright refusals (TSLA) and unsupported claims (AAPL) in
this sample.

The condition this experiment can't speak to is cross-ticker noise — whether a
finding from an unrelated company's session ever surfaces and *hurts* an answer. The
per-ticker filter in `retrieve_findings` should prevent it, but "should" is a code
guarantee, not a measurement, until this ablation is re-run with pairs that
deliberately interleave two tickers in the same session without clearing memory in
between. That's the natural next experiment if memory scoping is ever loosened (e.g.
a future cross-company comparison route needs findings from both tickers at once).

## What you learn

Long-term memory's value here wasn't "it retrieved the right fact I forgot" — it was
retrieval-independent: identical context, better-committed answers. That's a subtler
and, for a small instruction-following model, arguably more valuable effect than the
memory-as-lookup story usually told about vector-stored session history. It also means
this ablation's numbers are tied to `llama-3.1-8b-instant`'s specific tendency to hedge
without an anchor — worth re-running against the production default model before
treating +0.115 as a claim about FilingLens's memory design in general rather than
about this one model's behavior.
