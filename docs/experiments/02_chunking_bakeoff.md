# Experiment 02 — The retrieval paradigm bake-off

**Goal:** compare 3 fundamentally different retrieval paradigms — **vectorless**
(BM25 keyword search only, no embeddings, no Qdrant vector search), **vector**
(dense embeddings only), and **hybrid** (BM25 + dense fused via RRF, then
cross-encoder reranked) — across 3 chunking strategies, a 3×3 = 9-configuration
matrix, using hit@k/MRR/nDCG (hand-rolled, see
`src/filinglens/evals/retrieval_metrics.py`). Pick the winning paradigm and chunker
by hit@5 instead of assuming semantic search "should" beat keyword search.

Reproduce: `python scripts/day10_bakeoff.py` for the vector/hybrid columns
(retrieval must be indexed first via `scripts/day7_embed_and_index.py`), then
`python scripts/day10b_vectorless_bakeoff.py` for the vectorless column — added
2026-08-14, see "The vectorless paradigm" section below for why it was added after
the fact. Evaluated on the 40 answerable questions in the 50-question golden set
(the 10 unanswerable questions are excluded — they test the refusal path later, not
retrieval quality).

## Results

| chunker | Vectorless (BM25 only) | Vector (dense only) | Hybrid (BM25 + dense + rerank) |
|---|---|---|---|
| **Fixed** | 0.775 | 0.500 | **0.825** |
| Recursive | 0.750 | 0.575 | 0.750 |
| Section-aware | 0.750 | 0.600 | 0.750 |

(hit@5 shown; full hit@1/hit@10/nDCG@5/MRR breakdown per cell below.)

**Winner: fixed-token chunking + Hybrid RAG, hit@5 = 0.825.** Checkpoint target
(hit@5 ≥ 0.80): **PASS**.

<details>
<summary>Full metrics per configuration</summary>

| config | hit@1 | hit@5 | hit@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| **fixed / hybrid + rerank** | 0.400 | **0.825** | 0.900 | 0.557 | 0.571 |
| fixed / vectorless (BM25 only) | 0.450 | 0.775 | 0.850 | 0.573 | 0.580 |
| recursive / hybrid + rerank | 0.475 | 0.750 | 0.900 | 0.562 | 0.588 |
| section-aware / hybrid + rerank | 0.450 | 0.750 | 0.825 | 0.548 | 0.574 |
| recursive / vectorless (BM25 only) | 0.400 | 0.750 | 0.800 | 0.537 | 0.538 |
| section-aware / vectorless (BM25 only) | 0.350 | 0.750 | 0.825 | 0.516 | 0.523 |
| section-aware / vector (dense only) | 0.225 | 0.600 | 0.675 | 0.346 | 0.369 |
| recursive / vector (dense only) | 0.350 | 0.575 | 0.700 | 0.414 | 0.445 |
| fixed / vector (dense only) | 0.200 | 0.500 | 0.675 | 0.304 | 0.329 |

</details>

## The vectorless paradigm: added after the fact, and it changes the story

The original bake-off only tested `{vector (dense only), hybrid, hybrid+rerank}` —
it never included a pure BM25-only ("vectorless") mode, even though the plan's
Day 10 write-up talks about "three retrieval paradigms." That gap surfaced during a
later planning pass, and rather than leave it as an assumed number, it was actually
measured (`scripts/day10b_vectorless_bakeoff.py`, no LLM calls needed — pure
retrieval).

**The result reframes the whole experiment: vectorless (BM25-only) beats vector
(dense-only) on every single chunker** — 0.775 vs 0.500 for fixed, 0.750 vs 0.575 for
recursive, 0.750 vs 0.600 for section-aware. Dense embeddings alone are the *worst*
retrieval paradigm tested here, not a stepping stone toward hybrid. That's the
opposite of the "obviously better" assumption that semantic search beats keyword
search — and it makes sense in hindsight for this domain: 10-K questions are full of
exact, non-paraphrasable terms — ticker symbols, specific dollar figures, item
numbers, regulation names — that BM25 matches exactly and dense embeddings blur
together. Hybrid still wins overall (0.825), but the honest story is "hybrid beats a
strong BM25 baseline by a modest margin," not "vectors dramatically outperform
keyword search and hybrid perfects it."

One infrastructure note from measuring this: a server-side ticker-filtered BM25
query panics Qdrant on the section-aware collection specifically (`OffsetZero`
internal error, tied to 3 points that never finished indexing there per
`/collections` — 3583/3586 indexed). Fixed by filtering client-side instead (fetch
200 unfiltered candidates, filter by ticker in Python, truncate to top-10) — applied
to all three chunkers for methodological consistency, not just the broken one.

## The reranker's individual contribution (supplementary, not part of the headline 3 paradigms)

The Hybrid column above uses the full pipeline (BM25 + dense + reranker). Hybrid
*without* the reranker was also measured as an intermediate ablation step, to isolate
what reranking specifically contributes on top of fusion alone: fixed 0.675,
recursive 0.600, section-aware 0.725 hit@5. Reranking is worth roughly +0.03 to
+0.15 hit@5 on top of unranked hybrid fusion depending on chunker — a real
contribution, but a smaller one than the vectorless-vs-vector gap above. This isn't
one of the 3 headline paradigms (it's a component-level ablation *within* Hybrid),
so it's kept here rather than in the main table.

## Why fixed won — and why the win is narrower than expected

Every retrieval mode improves every chunker in the same order (dense → hybrid →
hybrid+rerank), confirming Days 7-9's finding holds regardless of chunking strategy:
hybrid search and reranking are each worth building. What's more interesting is that
**fixed-token chunking — the one that respects no structure at all — won the overall
comparison**, not section-aware chunking, which was the "obviously better" hypothesis
going in.

Breaking hit@5 down by category for the three `hybrid_rerank` configs shows where the
gap actually comes from:

| category | fixed | recursive | section-aware |
|---|---|---|---|
| numeric_lookup | 1.000 | 1.000 | 1.000 |
| mdna_reasoning | 1.000 | 0.889 | 1.000 |
| cross_year | 0.857 | 0.857 | 0.857 |
| risk_factors | 0.778 | 0.556 | 0.667 |
| cross_company | 0.333 | 0.333 | **0.000** |

Three observations:

1. **numeric_lookup and cross_year are identical across all three chunkers.** These
   questions ask for a specific stated figure or compare two already-known fiscal
   years — the answer is short and localized enough that any reasonable chunk size
   captures it, so chunking strategy doesn't matter here at all.

2. **risk_factors is where fixed pulls ahead (0.778 vs 0.667 vs 0.556).** Item 1A
   sections are long and full of distinct, similarly-worded risk paragraphs. Fixed
   chunking's arbitrary token windows sometimes straddle two adjacent risk paragraphs,
   and this apparently *helps* here — a chunk containing the tail of one risk and the
   head of the next gives the reranker two chances to match a query's phrasing rather
   than one. Section-aware chunking, obeying paragraph structure more strictly, keeps
   each risk more isolated, which should theoretically be "cleaner" but here means
   less lexical overlap per candidate.

3. **section-aware scored zero on cross_company questions** ("How does X's revenue
   compare to Y's?" — no single-ticker filter is possible for a two-company question).
   This lines up with the retrieval design, not chunking quality: cross-company
   questions get no ticker filter at all in this bake-off, so recall depends purely on
   whether the right chunks from *both* companies rank highly in an unfiltered search.
   This is a router problem, not a chunking problem — Phase 3's router (or the
   simplified single-route generation layer in this plan) needs to detect a
   comparison question and run two filtered retrievals instead of one unfiltered one.

## A necessary honesty check: the margin is inside the noise floor

fixed/hybrid_rerank beat the next two configs by exactly 3 questions out of 40 (33/40
vs 30/40). At n=40, that's a genuinely small gap, and cross_company alone (fixed 2/6,
section-aware 0/6) accounts for most of it — one category, six questions. If the
router fix above closes that gap, section-aware could plausibly retake the lead on a
larger question set. The honest conclusion is **"fixed and section-aware are close,
and the deciding factor is a retrieval-design limitation neither chunker actually
fixes,"** not "fixed chunking is definitively the better strategy." We still declare
fixed the winner per the plan's rule (highest hit@5, no exceptions) and use it as the
production default, but the margin is worth stating plainly rather than overselling.

## A bug we caught before trusting these numbers

The first version of this bake-off (on an earlier, larger golden set) showed recursive
chunking clearly losing to both other strategies even before reranking. That turned
out to be a data-integrity bug, not a real retrieval-quality gap: `RecursiveChunker`
trusted LangChain's `add_start_index` tracking to compute each chunk's character span,
and that tracking silently returns the wrong position when a phrase repeats elsewhere
in a 100k+ character filing — pointing a chunk's reported span at a completely
different section than its actual text. That corrupted the relevance judging (which
relies on character-span overlap) for about 28% of recursive's chunks. Recomputing
offsets with a forward-only substring search instead of trusting the library's
metadata fixed it (verified: mismatches dropped from 28% to under 1% across multiple
filings) — after the fix, recursive is competitive with the other two strategies
rather than a clear loser, which is the result above.

## What you learn

Hybrid retrieval and reranking are worth building regardless of chunking strategy —
every config improves in the same order. But *which* chunker wins is closer and more
category-dependent than "structure-aware chunking always wins" — and one of the
starkest differences we found (cross-company questions) turned out to be a retrieval
architecture gap, not a chunking gap. Also: don't trust a benchmark number until
you've spot-checked whether the underlying data is actually correct — the recursive
chunker's original "clear loser" result was a metadata bug, not a finding.
