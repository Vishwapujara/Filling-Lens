# Experiment 01 — Where bge-small-en-v1.5 works (and fails) on financial language

**Goal:** embed 20 real sentences pulled from our ingested 10-K filings, plot a
cosine-similarity heatmap, and find concrete cases where the embedding model helps
or hurts retrieval — rather than assuming a general-purpose sentence embedding
model behaves the same way on financial/legal prose as it does on everyday text.

**Setup:** 20 sentences, all copy-pasted from real chunks in
`data/processed/section_aware/` (chunk_id noted for each), except one deliberately
hand-written plain-English paraphrase used as a jargon-bridging probe. Embedded with
`BAAI/bge-small-en-v1.5`, compared pairwise with cosine similarity (vectors are
L2-normalized, so this is just the dot product).

Reproduce: `python scripts/day6_embedding_lab.py`

![Cosine similarity heatmap](assets/01_embedding_heatmap.png)

## 5 observations

**1. Generic risk-factor boilerplate collapses unrelated industries into one cluster.**
The single highest-similarity pair in the whole set (0.820) is NVIDIA's *"Competition
could adversely impact our market share and financial results"* against Netflix's
near-identical competitive-risk sentence — a chipmaker and a streaming service. 10-K
risk factor language is so formulaic that generic competitive-risk sentences are
nearly interchangeable across sectors in embedding space. For retrieval, this means
two companies' filings can score deceptively "similar" purely on legal tone, not
substance.

**2. Jargon-to-plain-English bridging works, but imperfectly.** We paired JPMorgan's
dense legal sentence about its "principal bank subsidiary... a national banking
association" with a hand-written plain-English paraphrase ("JPMorgan's biggest bank
is called JPMorgan Chase Bank, and it's a nationally chartered U.S. bank"). They
score 0.793 — the #2 pair overall, showing the model does capture the underlying
meaning across a big register shift. But it's still below same-register near-duplicate
pairs like AMD's two differently-worded foundry-dependency sentences (0.746),
suggesting shared vocabulary/register contributes to the score on top of pure meaning.

**3. Same company ≠ high similarity when the abstraction level differs — and can be
*lower* than a cross-company match at the same abstraction level.** Tesla's abstract
segment description ("The automotive segment includes the design, development,
manufacturing...") scores only 0.514 against Tesla's own concrete product spec
("Model Y is a compact SUV built on the Model 3 platform..."). That's *lower* than
Tesla's abstract description scores against Apple's completely unrelated abstract
business description (0.640). The model appears to cluster more on "this is
boilerplate business-segment prose" as a genre than on company identity — a real risk
for cross-company comparison retrieval if not paired with metadata filtering.

**4. Numeric magnitude alone doesn't create false-positive similarity — reassuring for
financial RAG.** Sentences that share a "$X billion" surface pattern but describe
unrelated facts stay low: NVIDIA's R&D-investment sentence vs. its H20 inventory
writedown-charge sentence scores only 0.477, and vs. Walmart's customer/store-count
scale sentence (also full of large numbers) scores 0.459 — both near the corpus floor
(see #5). Day 1's tiktoken lab showed dollar figures tokenize into awkward sub-word
pieces; this experiment shows that awkwardness doesn't translate into embeddings
conflating "big number" sentences with each other regardless of topic.

**5. There's a similarity floor around 0.35–0.40 for *any* two 10-K sentences.** Even
the least-related pair in the set — Pfizer's mission statement vs. Tesla's Model Y
spec — still scores 0.355, not close to zero. Every sentence here shares enough
"corporate filing" register that nothing drops near-orthogonal. Practically: a fixed
similarity threshold near 0.4 for retrieval or refusal is meaningless in this domain —
everything clears it from register alone — so Phase 2's reranker (and a properly
calibrated, empirically-chosen threshold in Phase 4) is doing real work, not just
polishing an already-good signal.

## Full pairwise data

Top 8 most similar pairs:

| similarity | sentence A | sentence B |
|---|---|---|
| 0.820 | NVDA-competition | NFLX-competition |
| 0.793 | JPM-legal-jargon | JPM-legal-PARAPHRASE (hand-written) |
| 0.746 | AMD-foundry-1 | AMD-foundry-2 |
| 0.735 | NVDA-competition | AMD-competition |
| 0.731 | AMD-competition | XOM-competition |
| 0.727 | PFE-mission-1 | PFE-mission-2 |
| 0.714 | NVDA-competition | NVDA-supply-chain |
| 0.675 | NFLX-competition | NVDA-supply-chain |

Bottom 8 least similar pairs:

| similarity | sentence A | sentence B |
|---|---|---|
| 0.392 | JPM-legal-PARAPHRASE | PFE-mission-1 |
| 0.388 | NVDA-H20-charge-dollar | JPM-legal-PARAPHRASE |
| 0.386 | AMD-foundry-1 | JPM-legal-jargon |
| 0.384 | WMT-scale-numbers | TSLA-product-concrete |
| 0.377 | JPM-legal-jargon | PFE-mission-1 |
| 0.376 | AMD-foundry-1 | TSLA-product-concrete |
| 0.355 | PFE-mission-1 | TSLA-product-concrete |
| 0.352 | AMD-foundry-2 | TSLA-product-concrete |

Selected diagnostic pairs (numeric-confound and abstraction-level probes):

| similarity | sentence A | sentence B |
|---|---|---|
| 0.477 | NVDA-RD-dollar | NVDA-H20-charge-dollar |
| 0.459 | NVDA-RD-dollar | WMT-scale-numbers |
| 0.514 | TSLA-segment-abstract | TSLA-product-concrete |
| 0.640 | TSLA-segment-abstract | AAPL-business |

## What you learn

A general-purpose sentence embedding model carries real, exploitable biases on
financial/legal text: it over-weights shared legal register (risk-factor boilerplate,
jargon) and business-description genre, and under-weights company identity when two
sentences sit at different levels of abstraction. It does *not*, reassuringly,
conflate sentences just because they share large dollar figures. All of this argues
for combining dense retrieval with metadata filters (ticker, item, fiscal year) and a
reranker rather than trusting raw cosine similarity — which is exactly the stack
Phase 2 builds next.
