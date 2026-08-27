"""Day 15: LLM-as-judge. A second LLM call scores a system-generated answer against
the golden set's gold_answer on a 1-5 scale, required to quote evidence from the
system's answer to justify the score rather than just emitting a bare number.

Retries once on malformed output, same pattern as faithfulness.py and
answer_relevancy.py (Day 14 found this class of scorer occasionally returns
non-JSON on smaller models — sampling flakiness, not a prompt bug).
"""

import json
import re

from filinglens.llm.groq_client import ask_groq, strip_think_tags

JUDGE_PROMPT = """Question: {question}

Gold (reference) answer: {gold_answer}

System's answer to evaluate: {system_answer}

First decide which case applies, then score using ONLY that case's rules.

CASE A — the gold answer itself is a refusal (it says the filing cannot answer this
question):
- If the system's answer ALSO declines to answer — for any reason, even worded
  differently from the gold answer's reason — this is CORRECT. Score 4 or 5. Do
  NOT score it low just because it is a refusal; matching refusals is the goal.
- Only score low (1-2) if the system confidently states a specific fact as if it
  were a real, verifiable answer, when no such fact should exist.

CASE B — the gold answer contains real facts/numbers (not a refusal):
- Check the system's answer against the gold answer's specific facts and numbers.
  If a number differs, name both numbers and the discrepancy explicitly. Do not
  confuse a percentage change with a dollar/absolute change — these are different
  units, e.g. "up 28%" is not the same claim as "up $28 billion."
- If the system's answer declines to answer or claims the filing lacks the
  information, this is a serious failure (score 1-2), because the gold answer
  proves the filing could actually answer it. This rule applies ONLY in Case B —
  never apply it in Case A.

Score 1-5:
5 = fully correct and complete (Case A: a correct refusal; Case B: matches gold's facts/numbers exactly)
4 = mostly correct — a minor omission or imprecision, no factual/numeric errors
3 = partially correct — misses an important detail, or has one numeric error
2 = mostly incorrect — touches the right topic but gets the substance or a key number wrong
1 = completely incorrect or irrelevant (Case B only: or wrongly refuses when gold proves it's answerable)

State which case applies and the specific comparison you made — do not just quote
the system's answer without comparing it to the gold answer.

Respond with ONLY a JSON object, no other text:
{{"score": <1-5 integer>, "case": "A" or "B", "justification": "<one sentence stating the specific comparison you made>"}}"""


def _extract_json(text: str) -> dict | None:
    text = strip_think_tags(text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_answer(
    question: str,
    gold_answer: str,
    system_answer: str,
    model: str | None = None,
    trace_name: str = "llm-judge",
) -> tuple[int | None, str]:
    """Returns (score, justification). score is None if the judge fails to produce
    a valid response after one retry — callers should treat that as unscoreable,
    not as a score of 0."""
    prompt = JUDGE_PROMPT.format(question=question, gold_answer=gold_answer, system_answer=system_answer)
    kwargs = {"model": model} if model else {}

    raw = ""
    for attempt in range(2):
        result = ask_groq(prompt, trace_name=trace_name, **kwargs)
        raw = result.answer
        parsed = _extract_json(raw)
        if parsed and isinstance(parsed.get("score"), (int, float)) and 1 <= parsed["score"] <= 5:
            return int(parsed["score"]), str(parsed.get("justification", ""))
        print(f"  [judge_answer] malformed response on attempt {attempt + 1}. Raw: {raw[:150]!r}")

    return None, "unscoreable — judge did not return a valid score after retry"
