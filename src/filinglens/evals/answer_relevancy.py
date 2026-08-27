"""RAGAS-style answer relevancy, implemented directly against Groq + bge-small rather
than via the `ragas` package (see faithfulness.py for why: a hard dependency conflict
with the langchain-core line our RecursiveChunker needs).

Methodology matches RAGAS's own published approach: generate N candidate questions
that the answer could plausibly be responding to, embed each with bge-small, and
score relevancy as the mean cosine similarity between those candidate questions and
the question actually asked. An answer that stays on-topic generates candidate
questions that closely resemble what was really asked; an answer that drifts
off-topic generates candidates that look nothing like it. A correct refusal still
generates candidates about the topic it declined to answer, so this penalizes
off-topic drift, not refusals.
"""

import json
import re

import numpy as np

from filinglens.index.embedder import embed
from filinglens.llm.groq_client import ask_groq, strip_think_tags

N_CANDIDATES = 3

GENERATE_PROMPT = """Answer:
\"\"\"
{answer}
\"\"\"

Generate {n} different questions that this answer could plausibly be responding to.
Respond with ONLY a JSON array of strings, no other text:
["question 1", "question 2", "question 3"]"""


def _extract_json_array(text: str) -> list[str] | None:
    text = strip_think_tags(text)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        candidates = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return candidates if candidates and all(isinstance(c, str) for c in candidates) else None


def answer_relevancy_score(
    question: str, answer: str, model: str | None = None, trace_name: str = "answer-relevancy"
) -> float:
    """Returns the mean cosine similarity between the actual question and N
    candidate questions generated from the answer alone (0.0 if generation still
    fails to produce a parseable list after one retry — see faithfulness_score for
    why a retry: occasional malformed-JSON flakiness on smaller models, not
    reproducible on a fixed input)."""
    prompt = GENERATE_PROMPT.format(answer=answer, n=N_CANDIDATES)
    kwargs = {"model": model} if model else {}

    candidates = None
    for attempt in range(2):
        result = ask_groq(prompt, trace_name=trace_name, **kwargs)
        candidates = _extract_json_array(result.answer.strip())
        if candidates:
            break
        print(f"  [answer_relevancy_score] malformed response on attempt {attempt + 1}. Raw: {result.answer[:150]!r}")

    if not candidates:
        return 0.0

    question_vec = embed([question])[0]
    candidate_vecs = embed(candidates)
    similarities = candidate_vecs @ question_vec  # bge-small embeddings are pre-normalized
    return float(np.mean(similarities))
