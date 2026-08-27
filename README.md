# FilingLens

A production-style RAG system for answering questions over SEC 10-K filings. It combines
hybrid retrieval (BM25 + dense embeddings) with cross-encoder reranking, a LangGraph router
that classifies and routes each question, a three-layer agent memory (short-term, long-term,
episodic), and a CI-gated evaluation harness built on RAGAS and LLM-as-judge scoring.

Filings are ingested from SEC EDGAR, parsed and chunked with three interchangeable
strategies, embedded with `bge-small-en-v1.5`, and indexed in Qdrant. Every answer is
grounded with a chain-of-thought reasoning trace, per-claim citations back to the source
filing, and a calibrated refusal path for questions the filings can't answer. All LLM
calls run through Groq and are traced end-to-end in Langfuse.

## Model benchmark

50 identical golden-set questions, identical retrieved context, two models via Groq:

| Metric | Llama 3.3 70B | gpt-oss-120b | Winner |
|---|---|---|---|
| Faithfulness (avg) | **0.956** | 0.947 | Llama 3.3 70B |
| Hallucination rate (judge < 3) | **4.0%** | 6.0% | Llama 3.3 70B |
| Cost / query | $0.00228 | **$0.00083** | gpt-oss-120b (2.8×) |
| p50 latency | **1,135 ms** | 28,056 ms | Llama 3.3 70B (24.7×) |

Llama 3.3 70B wins 3 of 4 metrics and stays the default — its 24.7× latency
advantage over gpt-oss-120b matters more for an interactive tool than
gpt-oss-120b's lower per-query cost. Full write-up, category breakdown, and
worked examples: [`docs/model_benchmark.md`](docs/model_benchmark.md) and
[`docs/experiments/04_model_benchmark.md`](docs/experiments/04_model_benchmark.md).

## Phase 0 setup (Days 1-2)

1. **Python env**
   ```
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   .venv\Scripts\pip install -e .
   ```

2. **Fill in `.env`** (copied from `.env.example`):
   - `SEC_USER_AGENT` — your real name + email, required by SEC's fair-access policy
   - `GROQ_API_KEY` — from https://console.groq.com/keys

3. **Start Qdrant + Langfuse**
   ```
   docker compose up -d
   ```
   Open http://localhost:3000, create an account + project (first run only), then copy
   its API keys into `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` in `.env`.

4. **Day 1 — fetch a filing + tokenizer mini-lab**
   ```
   .venv\Scripts\python scripts\day1_fetch_filing.py
   .venv\Scripts\python scripts\day1_tiktoken_lab.py
   ```

5. **Day 2 — tracer bullet**
   ```
   .venv\Scripts\python scripts\day2_tracer_bullet.py
   ```
   Checkpoint: the trace should appear in the Langfuse UI with token count and latency.

## Layout

```
src/filinglens/       # library code
  edgar/              # SEC EDGAR client + rate limiter
  embeddings.py        # bge-small-en-v1.5 wrapper
  vectorstore.py        # Qdrant helpers
  llm/groq_client.py       # Groq calls (llama-3.3-70b-versatile), traced to Langfuse
scripts/               # one script per day's checkpoint
data/raw/              # downloaded filings (gitignored)
docs/experiments/      # write-ups for the 6 checkpoint experiments
```
