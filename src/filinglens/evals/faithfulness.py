"""RAGAS-style faithfulness, implemented directly against Groq rather than via the
`ragas` package: it has a hard dependency conflict with the modern langchain-core
line our RecursiveChunker needs (langchain-text-splitters 1.x vs. ragas's langchain
0.2.x pin), and forcing an old langchain-core back in breaks already-working code.
The methodology matches RAGAS's own published approach: decompose the answer into
individual factual claims, then check each claim against the retrieved context.
faithfulness = (# claims supported by context) / (# total claims).

Decomposition and verification are combined into a single Groq call per answer
(rather than one decompose call + one verify call per claim) — the first version of
this scorer resent the full context in a separate call per claim and burned through
the free tier's daily token quota in a handful of answers.
"""

import json
import re

from filinglens.llm.groq_client import ask_groq, strip_think_tags

SCORE_PROMPT = """Context:
\"\"\"
{context}
\"\"\"

Answer to check:
\"\"\"
{answer}
\"\"\"

Break the answer into individual, standalone factual claims (strip citation tags like
[TICKER FY... Item ...]). For each claim, decide whether it is directly supported by
the context above. If the answer is a refusal with no factual claims about the
company, respond with exactly: NONE

Otherwise respond with ONLY a JSON array, no other text:
[{{"claim": "...", "supported": true|false}}, ...]"""


def _extract_json_array(text: str) -> list[dict] | None:
    text = strip_think_tags(text)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def faithfulness_score(
    answer: str, contexts: list[str], model: str | None = None, trace_name: str = "faithfulness-score"
) -> tuple[float, int, int]:
    """Returns (score, supported_count, total_claims). A refusal with no factual
    claims scores 1.0 (nothing unsupported was asserted) by convention, matching how
    RAGAS itself treats claim-free answers.

    Retries once on a malformed response before giving up — the Day 14 eval found
    this scorer occasionally returns non-JSON on smaller models (not reproducible on
    a fixed input, i.e. genuine sampling flakiness, not a prompt bug), the same
    failure mode `grounded_qa.answer_question` already retries once for."""
    context_block = "\n\n".join(contexts)
    prompt = SCORE_PROMPT.format(context=context_block, answer=answer)
    kwargs = {"model": model} if model else {}

    for attempt in range(2):
        result = ask_groq(prompt, trace_name=trace_name, **kwargs)
        text = strip_think_tags(result.answer.strip())
        if text.upper().startswith("NONE"):
            return 1.0, 0, 0

        claims = _extract_json_array(text)
        if claims:
            supported = sum(1 for c in claims if c.get("supported") is True)
            return supported / len(claims), supported, len(claims)

        if attempt == 0:
            print(f"  [faithfulness_score] malformed response on attempt 1, retrying. Raw: {text[:150]!r}")

    # model didn't follow the format twice in a row — treat as unscoreable rather than crash
    print(f"  [faithfulness_score] malformed response on both attempts, giving up. Raw: {text[:150]!r}")
    return 0.0, 0, 0
